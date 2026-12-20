"""B3 generation (down only): [year calm tree] -> per 6-d segment [C1, C2a/b] tau1-4, sig5, K1, K2a/b -> per level
[C_s] W_s (residual r) K_s -> A6 (DF route) or A3 / theta3 (AR-last route)."""
import copy
import math

import numpy as np
import torch

from b1.b3core import (CYData, LI, NB, SMALLN, SPLIT3, TI_TOP, TState3, a3_d, build3, build_top, calm_decode, cy_split,
                       cy_tokens, klen, rbase, top_days)
from b1.core import KINDS, SPL, TState, children, n_of, run_len


class Gen3:
    def __init__(self, top, low, bins, a6, st, seqs, nsamp, var, dev, seed, real_from=None):
        """real_from: None (generate everything) or a kind (24 / 12 / 6): real values at that kind and above, model below."""
        self.top, self.low, self.a6s, self.st, self.dev = top, low, a6, st, dev
        self.calm = var == 'B3c'
        self.rep = [q for q in seqs for _ in range(nsamp)]
        real = real_from is not None
        ts = TState3(TState(self.rep, st, dev, real=real), self.rep, dev, real=real)
        if real:
            for K in KINDS:
                if K < real_from:
                    ts.hk[K][..., [0, 1, 3, 4]] = 0
            for K in ts.cn:
                if K < real_from and not self.calm:
                    ts.cn[K].zero_()
        else:
            for col, nm in ((0, 'V'), (1, 'E')):
                ts.hk[144][..., col] = torch.tensor(np.stack([q['h'][144][nm] for q in self.rep]), dtype=torch.float32, device=dev)
        ts.m6raw = ts.hk[144][..., 0].clone()
        ts.calm_on = self.calm
        self.ts = ts
        self.B = len(self.rep)
        self.bb = torch.arange(self.B, device=dev)
        self.mid = {t: torch.tensor((b.fe[:, :-1] + b.fe[:, 1:]) / 2, dtype=torch.float32, device=dev) for t, b in bins.items()}
        self.gen = torch.Generator(device=dev).manual_seed(seed)
        self.n6 = ts.hk[144].shape[1]
        self.H = int(ts.nh.max())
        self.ent = {}
        self.stats = dict(neg_units=0, neg_rows=0, neg_fail=0, units=0, th_redraw_rows=0, th_fail=0, th_units=0)

    # ------------------------------------------------------------ sampling
    @torch.no_grad()
    def sample(self, net, toks, typ, tid, ncls=None):
        x, role, m, cond = toks
        hq = net.trunk(x, role, m, cond, torch.full((self.B,), tid, device=self.dev))
        lc = net.head_c(hq)
        if ncls is not None:
            lc = lc.masked_fill(torch.arange(NB, device=self.dev)[None] >= ncls[:, None], -1e9)
        pc = torch.softmax(lc, -1)
        c = torch.multinomial(pc, 1, generator=self.gen).squeeze(1)
        f = torch.multinomial(torch.softmax(net.fine(hq, c), -1), 1, generator=self.gen).squeeze(1)
        e = -(pc * torch.log(pc.clamp_min(1e-12))).sum(-1)
        a = self.ent.setdefault(typ, [0., 0])
        a[0] += float(e.sum())
        a[1] += self.B
        v = self.mid[typ][c, f] if typ in self.mid else None
        return c, v

    def low_draw(self, typ, i, ncls=None):
        ii = torch.full((self.B,), i, device=self.dev)
        return self.sample(self.low, build3(self.ts, typ, self.bb, ii, None, self.a6s), typ, LI[typ], ncls)

    # ------------------------------------------------------------ calm
    def calm_split(self, typ, i):
        ts = self.ts
        s, _ = SPLIT3[typ]
        (ka_, ia), (kb_, ib) = children(s, i)
        kp = SPL[s][1]
        N = ts.cn[kp][:, i]
        Ha, Hb = klen(ka_), klen(kb_)
        lo, hi = (N - Hb).clamp_min(0), N.clamp(max=Ha)
        small = N <= SMALLN
        ncls = torch.where(small, (hi - lo + 1).long(), torch.full_like(N, NB).long())
        c, x = self.low_draw(typ, i, ncls)
        Na = calm_decode(N, Ha, Hb, small, c, x)
        ts.cn[ka_][:, ia] = Na
        ts.cn[kb_][:, ib] = N - Na

    def year_tree(self):
        ts = self.ts
        D = CYData(self.rep, self.dev)
        q = [(0, self.n6, ts.Ntot.clone())]
        while q:
            a, L, N = q.pop(0)
            if L == 1:
                ts.cn[144][:, a] = N
                continue
            La = cy_split(L)
            aa, LL = torch.full((self.B,), a, device=self.dev), torch.full((self.B,), L, device=self.dev)
            qf, cond, Np, _, Ha, Hb = D.stats(self.bb, aa, LL, N)
            lo, hi = (N - Hb).clamp_min(0), torch.minimum(N, Ha)
            small = N <= SMALLN
            ncls = torch.where(small, (hi - lo + 1).long(), torch.full_like(N, NB).long())
            c, x = self.sample(self.top, cy_tokens(qf, cond), 'CY', TI_TOP['CY'], ncls)
            Na = calm_decode(N, Ha, Hb, small, c, x)
            q += [(a, La, Na), (a + La, L - La, N - Na)]

    # ------------------------------------------------------------ top
    def top_unit(self, j):
        ts, B = self.ts, self.B
        jj = torch.full((B,), j, device=self.dev)
        todo = torch.ones(B, dtype=torch.bool, device=self.dev)
        self.stats['units'] += 1
        tries = 0
        while todo.any() and tries < 20:
            tries += 1
            for k in range(4):
                t = f'T{k + 1}'
                _, v = self.sample(self.top, build_top(ts, t, self.bb, jj), t, TI_TOP[t])
                ts.tau[:, j, k] = torch.where(todo, v, ts.tau[:, j, k])
            c, _ = self.sample(self.top, build_top(ts, 'S5', self.bb, jj), 'S5', TI_TOP['S5'],
                               torch.full((B,), 2, device=self.dev))
            ts.sig[:, j] = torch.where(todo, 2. * c - 1, ts.sig[:, j])
            days = top_days(ts.m6raw[:, j], ts.SS[:, j], ts.tau[:, j], ts.sig[:, j], ts.g[:, j])
            neg = (days < 0).any(1)
            ok = todo & ~neg
            ts.hk[24][:, 6 * j:6 * j + 6, 0] = torch.where(ok[:, None], days, ts.hk[24][:, 6 * j:6 * j + 6, 0])
            if tries == 1 and (todo & neg).any():
                self.stats['neg_units'] += 1
            self.stats['neg_rows'] += int((todo & neg).sum())
            todo = todo & neg
        if todo.any():                       # flat days (never happened in B2); counted
            self.stats['neg_fail'] += int(todo.sum())
            ts.hk[24][:, 6 * j:6 * j + 6, 0] = torch.where(todo[:, None], ts.m6raw[:, j][:, None].expand(-1, 6),
                                                          ts.hk[24][:, 6 * j:6 * j + 6, 0])
        self.derive_upper(j)

    def derive_upper(self, j):
        hk = self.ts.hk
        d = hk[24][:, 6 * j:6 * j + 6, 0]
        for h in (0, 1):
            dd = d[:, 3 * h:3 * h + 3]
            hk[72][:, 2 * j + h, 0] = dd.mean(1)
            hk[48][:, 2 * j + h, 0] = dd[:, 1:].mean(1)
            f1 = torch.where(hk[144][:, j, 0] > 0, .5 * hk[72][:, 2 * j + h, 0] / hk[144][:, j, 0].clamp_min(1e-6), torch.full_like(dd[:, 0], .5))
            hk[72][:, 2 * j + h, 3] = (f1 - .5).abs()
            V72 = hk[72][:, 2 * j + h, 0]
            fa = torch.where(V72 > 0, dd[:, 0] / 3 / V72.clamp_min(1e-6), torch.full_like(V72, 1 / 3))
            hk[24][:, 6 * j + 3 * h, 3] = (fa - 1 / 3).abs()
            hk[48][:, 2 * j + h, 3] = (fa - 1 / 3).abs()
            V48 = hk[48][:, 2 * j + h, 0]
            fb = torch.where(V48 > 0, .5 * dd[:, 1] / V48.clamp_min(1e-6), torch.full_like(V48, .5))
            hk[24][:, 6 * j + 3 * h + 1, 3] = hk[24][:, 6 * j + 3 * h + 2, 3] = (fb - .5).abs()

    # ------------------------------------------------------------ splits
    def k_split(self, typ, i):
        ts = self.ts
        s, _ = SPLIT3[typ]
        kp = SPL[s][1]
        (ka_, ia), (kb_, ib) = children(s, i)
        P = ts.hk[kp][:, i]
        _, f = self.low_draw(typ, i)
        A, Bc = ts.hk[ka_][:, ia], ts.hk[kb_][:, ib]
        r = torch.where(P[:, 2] > 0, A[:, 2] / P[:, 2].clamp_min(1e-6), torch.zeros_like(f))
        ok = (A[:, 2] > 0) & (Bc[:, 2] > 0) & (P[:, 1] > 0)
        f = torch.where(ok, f, r)
        ts.hk[ka_][:, ia, 1] = f * P[:, 1]
        ts.hk[kb_][:, ib, 1] = (1 - f) * P[:, 1]
        ts.hk[ka_][:, ia, 4] = ts.hk[kb_][:, ib, 4] = torch.where(ok, (f - r).abs(), torch.zeros_like(f))

    def w_split(self, typ, i):
        ts = self.ts
        s, _ = SPLIT3[typ]
        kp = SPL[s][1]
        (ka_, ia), (kb_, ib) = children(s, i)
        p, fb, _ = rbase(ts, kp, self.bb, torch.full((self.B,), i, device=self.dev))
        _, r = self.low_draw(typ, i)
        f = torch.sigmoid(torch.log(fb / (1 - fb)) + r)
        f = torch.where(p > 0, f, torch.full_like(f, .5))
        ts.hk[ka_][:, ia, 0] = 2 * p * f
        ts.hk[kb_][:, ib, 0] = 2 * p * (1 - f)
        ts.hk[ka_][:, ia, 3] = ts.hk[kb_][:, ib, 3] = (f - .5).abs()

    def set_run(self):
        V24 = self.ts.hk[24][..., 0].cpu().numpy()
        self.ts.run = torch.tensor(np.stack([run_len(V24[n], self.rep[n]['doyi'][::24], self.st.med24) for n in range(self.B)]),
                                   dtype=torch.float32, device=self.dev)

    # ------------------------------------------------------------ passes
    def skeleton(self, start_s=0):
        if start_s == 0:
            if self.calm:
                self.year_tree()
            for j in range(self.n6):
                if self.calm:
                    self.calm_split('C1', j)
                    for i in (2 * j, 2 * j + 1):
                        self.calm_split('C2a', i)
                        self.calm_split('C2b', i)
                self.top_unit(j)
                self.k_split('K1', j)
                for i in (2 * j, 2 * j + 1):
                    self.k_split('K2a', i)
                    self.k_split('K2b', i)
            start_s = 3
        self.set_run()
        for s in (3, 4, 5):
            if s < start_s:
                continue
            for i in range(n_of(SPL[s][1], self.H)):
                if self.calm:
                    self.calm_split(f'C{s}', i)
                self.w_split(f'W{s}', i)
                self.k_split(f'K{s}', i)

    def a6(self):
        for i in range(n_of(6, self.H)):
            _, v = self.low_draw('A6', i)
            self.ts.A6[:, i] = v

    def arlast(self):
        ts, B = self.ts, self.B
        V3 = ts.hk[3][..., 0]
        for i in range(n_of(3, self.H)):
            _, A = self.low_draw('A3', i)
            ts.A3[:, i] = A
            todo = torch.ones(B, dtype=torch.bool, device=self.dev)
            tries = 0
            self.stats['th_units'] += 1
            while todo.any() and tries < 20:
                tries += 1
                _, th = self.low_draw('TH3', i)
                d = a3_d(A, th)
                neg = (d < -1).any(1)
                ok = todo & ~neg
                ts.hk[1][:, 3 * i:3 * i + 3, 0] = torch.where(ok[:, None], V3[:, i, None] * (1 + d), ts.hk[1][:, 3 * i:3 * i + 3, 0])
                if tries > 1:
                    self.stats['th_redraw_rows'] += int(todo.sum())
                todo = todo & neg
            if todo.any():                   # theta of the most even shape (-1, -1, 2) / sqrt 6; counted
                self.stats['th_fail'] += int(todo.sum())
                d = a3_d(A, torch.full_like(A, 1.5 * math.pi))
                ts.hk[1][:, 3 * i:3 * i + 3, 0] = torch.where(todo[:, None], V3[:, i, None] * (1 + d), ts.hk[1][:, 3 * i:3 * i + 3, 0])

    def fork(self):
        g = copy.copy(self)
        ts = copy.copy(self.ts)
        ts.hk = {K: x.clone() for K, x in self.ts.hk.items()}
        ts.cn = {K: x.clone() for K, x in self.ts.cn.items()}
        for nm in ('tau', 'sig', 'A6', 'A3', 'run'):
            setattr(ts, nm, getattr(self.ts, nm).clone())
        g.ts = ts
        g.stats, g.ent = dict(self.stats), {k: list(v) for k, v in self.ent.items()}
        return g
