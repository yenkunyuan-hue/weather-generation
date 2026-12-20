"""B15 supplement 2: ways of re-running a month block. Sampling only. Upper levels A (or TopJ-ctx), lower chain K, rule sB12.
A column = from where on each level is drawn again when block b = segments [a, e) fails (days relative to 6 a, "keep" = everything before):

  column        TopM from   TopJ from   states   W3    W4    W5/A6   hourly
  R-top         b           a           0        0     0     0       0         (= b15s sB12-A)
  R-J           kept        a           0        0     0     0       0         10 failures in a row -> R-top
  R-head        kept        a + 2       +10      +9    +8    +7      +6        10 failures in a row -> R-top; also -sched, -year
  R-half        b           a - 2       -12      -12   -12   -12     -12
  R-full        b - 1       a(b-1)      .. all from the start of block b - 1
  R-tail        b           a           -3       -5    -6    -7      -8        daily means of b - 1 kept, its lower detail redrawn
  R-top-W       b           a           0  ..    16 upper candidates, one drawn with weight P(calm within both tolerances | daily means)
First attempt of every block: goes on from the provisional part H of block b - 1 (b15s). R-head*: H is longer, so that its first
6-d segment is final at the hourly level: TopJ 3 segments, states 15 d, W3 12, W4 11, W5 / A6 10 d, hourly 6 d.
Failed attempts all start from the state at the beginning of block b. Columns that touch b - 1 check both blocks.
python -m b1.b15r_gen run COL 0 GROUP[,GROUP..]      COL as above + '-ctx' for TopJ-ctx     GROUP hold | eval | train | q4 | yYYYY
python -m b1.b15r_gen free J-A|J-K 0 GROUP[,..]      real 6-d quantities, TopJ-ctx, no re-runs ('J-A-ctx'); free M-A: 's0-ctx-A'
"""
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

import b1.b15s_gen as S
from b1.b15r_ctx import MDIR as CDIR
from b1.b15r_ctx import build_Jc, load_ctx
from b1.b15s_gen import (BSEG, CALM, G13, GEN, H, JT, KMAX, MI, MTYPES, N6, NBLK, PIN, SLOTS, SPL, build_J, build_M, dev, groups, mdecode,   # noqa
                         mpartial, mtypes, n_of, sample_x, set_c3, shape_decode, solve_log)
from b1.prep import OUT

SMOKE = bool(os.environ.get('B15S_SMOKE'))
RD = f'{OUT}/b15r' + ('/smk' if SMOKE else '')
GDIR = f'{RD}/gen'
TRYMAX, YMAX, NFB, NW, DFB = 50, 20, 10, 16, S.DFB
LA0 = dict(J=2, S=9, W3=6, W4=5, W5=4, A6=4, DF=0)                        # provisional part: TopJ segments, the others days
LAH = dict(J=3, S=15, W3=12, W4=11, W5=10, A6=10, DF=6)
Z0 = dict(S=0, W3=0, W4=0, W5=0, A6=0, DF=0)
# M, J: offsets in blocks / segments (M None: kept)
MODES = {'R-top': dict(M=0, J=0, **Z0), 'R-J': dict(M=None, J=0, **Z0), 'R-head': dict(M=None, J=2, S=10, W3=9, W4=8, W5=7, A6=7, DF=6),
         'R-half': dict(M=0, J=-2, **{k: -12 for k in Z0}), 'R-full': 'block', 'R-tail': dict(M=0, J=0, S=-3, W3=-5, W4=-6, W5=-7, A6=-7, DF=-8)}
HKL = {144: 'J', 72: 'J', 48: 'J', 24: 'J', 12: 'W3', 6: 'W4', 3: 'W5'}


def rcol(col):
    ctx = col.endswith('-ctx')
    c = col[:-4] if ctx else col
    w = c == 'R-top-W'
    cum = 'sched' if c.endswith('-sched') else 'year' if c.endswith('-year') else 'cum'
    c = c.replace('-sched', '').replace('-year', '')
    return dict(mode='R-top' if w else c, ctx=ctx, W=w, cum=cum, la=LAH if c == 'R-head' else LA0, fb=c in ('R-J', 'R-head'))


class Re(S.Blocks):
    def __init__(self, col, seed, years, nsamp, gseed):
        self.o = rcol(col)
        super().__init__('sB12-A', seed, years, nsamp, gseed)
        self.bJ = build_J
        if self.o['ctx']:
            self.jnet, self.bJ = load_ctx(f'{CDIR}/J_A_s{seed}.pt', dev), build_Jc
        if self.o['W']:
            from b1.b15r_w import WNet
            self.wn = WNet().to(dev)
            self.wn.load_state_dict(torch.load(f'{RD}/m/w.pt', map_location=dev))
        N = self.N
        self.A.update({f'd{s}': torch.zeros(N, 366 * k, device=dev) for s, k in ((3, 1), (4, 2), (5, 4))})         # dead-end flag of every split
        self.U.update(d3=24, d4=12, d5=6)
        self.LV = dict(six='M', days='J', c3='S', A6='A6', x='DF', x0='DF', v='DF', ghi='DF', d3='W3', d4='W4', d5='W5', **{f'hk{K}': l for K, l in HKL.items()})
        self.A0 = {k: v.clone() for k, v in self.A.items()}
        self.Cs = self.Csrc[self.yi]

    # ---------------------------------------------------- from where each level is drawn
    def starts(self, b, mode):
        """absolute: M block, J segment, others day."""
        a, la = int(BSEG[b]), self.o['la']
        if mode == 'cont':
            p = dict(M=b + 2, J=a + la['J'], **{k: 6 * a + la[k] for k in Z0})
        else:
            m = MODES['R-top' if b == 0 else mode]
            if m == 'block':
                p = dict(M=b - 1, J=int(BSEG[b - 1]), **{k: 6 * int(BSEG[b - 1]) for k in Z0})
            else:
                p = dict(M=b + 2 if m['M'] is None else b, J=a + m['J'], **{k: 6 * a + m[k] for k in Z0})
        p['J'] = min(p['J'], N6)
        for k in Z0:
            p[k] = min(p[k], 366)
        return p

    def top2(self, b, r, six, days, p):
        """TopM blocks p[M] .. b+2, TopJ segments p[J] .. e+la-1 in place. -> X (TopJ inputs), solver failures."""
        B, fail = len(r), 0
        e1, jend = min(b + 3, NBLK), min(int(BSEG[b + 1]) + self.o['la']['J'], N6)
        F = {k: v[r] for k, v in self.F.items()}
        keep = torch.full((B,), float(self.on), device=dev)
        for i in range(p['M'], e1):
            n, a = int(BSEG[i + 1] - BSEG[i]), int(BSEG[i])
            f, g, gK, w = F['f'], F['g'][:, i], F['gK'][:, i], self.W[i][r]
            X, known = torch.zeros(B, len(MTYPES), dtype=torch.float64, device=dev), torch.zeros(B, len(MTYPES), dtype=torch.bool, device=dev)
            dec = lambda: mdecode(X, n, f[:, i, 0], f[:, i, 1], f[:, i, 3], f[:, i, 4], w, g, gK)
            vals = dec()
            ii = torch.full((B,), i, device=dev)
            prev = six[:, a - 2:a].float() if i else torch.zeros(B, 2, 4, device=dev)
            for t in mtypes(n):
                x, mk, cd = build_M(F['ff'], ii, n, X, known, mpartial(vals[:4], known, n), prev, ii > 0, g, gK, keep, MI[t])
                hq = self.mnet.trunk(x, mk, cd, torch.full((B,), MI[t], device=dev))
                c, fi = GEN.draw(self.mnet, hq, self.gen, t.endswith('S'))
                X[:, MI[t]] = c.double() if fi is None else self.mid['M'][(t, n)][c, fi]
                known[:, MI[t]] = True
                if t.endswith('S') or t[-2] == 'V':
                    vals = dec()
            fail += int((vals[4] > 0).sum())
            six[:, a:a + n] = torch.stack(vals[:4], -1)
        e0 = int(BSEG[e1])
        m6, s6, k6, sk6 = six.unbind(-1)
        d = lambda x: x.float()
        dd = torch.zeros_like(m6)
        dd[:, 1:e0 - 1] = m6[:, 2:e0] - m6[:, :e0 - 2]
        gs = torch.where(dd != 0, torch.sign(dd), torch.ones_like(dd)).float()
        st = self.st
        X = dict(m6=d(m6), s6=d(s6), k6=d(k6), zs6=d((s6 - st.g_mu[0]) / st.g_sd[0]), zsk6=d((sk6 - st.g_mu[1]) / st.g_sd[1]), g=gs,
                 doy=self.doy6[self.yi[r]], days=days.float())
        bb, n6 = torch.arange(B, device=dev), torch.full((B,), N6, device=dev)
        Cf = F['f'][..., 2].float() * float(self.on)
        for j in range(p['J'], jend):
            blk = int(np.searchsorted(BSEG, j, side='right') - 1)
            L = int(BSEG[blk + 1] - BSEG[blk])
            pos = torch.tensor([[(j - BSEG[blk]) / 5, float(L == 6)]], dtype=torch.float32, device=dev).expand(B, 2)
            jj = torch.full((B,), j, device=dev)
            tau = torch.zeros(B, 4, dtype=torch.float64, device=dev)
            for k, t in enumerate(JT):
                x, mk, cd = self.bJ(X, bb, jj, n6, tau, k, Cf[:, blk], keep, pos)
                hq = self.jnet.trunk(x, mk, cd, torch.full((B,), k, device=dev))
                c, fi = GEN.draw(self.jnet, hq, self.gen, t == 'S5')
                if fi is None:
                    sg = 2. * c - 1
                else:
                    tau[:, k] = self.mid['J'][t][c, fi]
            dy, fl, _ = solve_log(shape_decode(tau, sg, gs[:, j]), m6[:, j], s6[:, j])
            fail += int(fl.sum())
            days[:, j] = dy
            X['days'][:, j] = dy.float()
        return X, fail

    def tol(self, b, r):
        """block tolerance, cumulative tolerance up to block b (hours)."""
        tot = self.Cs[r].sum(1)
        f = dict(cum=.02, sched=.06 - .04 * b / 11, year=1e9)[self.o['cum']]
        return .12 * tot / 12, f * tot

    def pick(self, b, r, days):
        """R-top-W: days (B * NW, N6, 6) -> index of the drawn candidate per row (B,)."""
        B = len(r)
        a, e = int(BSEG[b]) * 6, torch.minimum(torch.tensor(int(BSEG[b + 1]) * 6, device=dev), self.ndy[self.yi[r]])
        nd = (e - a).repeat_interleave(NW)
        D = days.reshape(B * NW, -1)[:, a:int(BSEG[b + 1]) * 6].float()
        D = torch.nn.functional.pad(D, (0, 36 - D.shape[1])) * (torch.arange(36, device=dev)[None] < nd[:, None])
        doy = (2 * np.pi * (a + e).float() / 2 / 365.25).repeat_interleave(NW)
        m, s = (x.double().view(B, NW) for x in self.wn(D, nd.float(), doy))
        tb, tc = self.tol(b, r)
        C, c0 = self.Cs[r, b], self.cum0[r]
        lo, hi = torch.maximum(C - tb, C - c0 - tc), torch.minimum(C + tb, C - c0 + tc)
        cdf = lambda x: .5 * (1 + torch.erf(((x[:, None] - m) / s) / 2 ** .5))
        w = (cdf(hi + .5) - cdf(lo - .5)).clamp_min(0) + 1e-9
        self.pw.append((float((w.max(1).values).mean()), float(w.mean())))
        return torch.arange(B, device=dev) * NW + torch.multinomial(w, 1, generator=self.gen).squeeze(1)

    @torch.no_grad()
    def attempt(self, b, r, mode):
        B, T0 = len(r), time.time()
        a, e = int(BSEG[b]), int(BSEG[b + 1])
        D, la, p = 6 * e, self.o['la'], self.starts(b, mode)
        day = dict(p, M=6 * int(BSEG[min(p['M'], NBLK)]), J=6 * p['J'])
        A = {}
        src = self.base
        for k, t in src.items():
            x = t[r].clone()
            i0 = day[self.LV[k]] * 24 // self.U[k]
            if k.startswith('hk'):
                x[:, i0:, [0, 1, 3, 4]] = 0.
            elif k == 'x':
                if i0 < H:
                    x[:, :, i0:] = torch.randn(B, 2, H - i0, device=dev, generator=self.gen)
            elif k == 'x0':
                x[:, :, i0:] = 0.
            else:
                x[:, i0:] = 0.
            A[k] = x
        six, days = A['six'], A['days']
        if self.o['W']:
            rep = lambda z: z.repeat_interleave(NW, 0)
            s16, d16 = rep(six), rep(days)
            X, fail = self.top2(b, rep(r), s16, d16, p)
            k = self.pick(b, r, d16)
            six, days, X, fail = s16[k], d16[k], {n: v[k] for n, v in X.items()}, fail // NW
            A['six'], A['days'] = six, days
            del s16, d16
        else:
            X, fail = self.top2(b, r, six, days, p)
        G, ts, y = self.setup(r)
        for K in S.KINDS:
            ts.hk[K] = A[f'hk{K}'] if K > 2 else self.hk0[K][:1]
        jend = min(e + la['J'], N6)
        ts.hk[144][..., 0], ts.hk[144][..., 1] = X['m6'], X['k6'] * ts.hk[144][..., 2]
        ts.m6raw, ts.s6raw, ts.SS, ts.g = X['m6'], X['s6'], 6 * X['s6'] ** 2, X['g']
        ts.given = torch.stack([X['zs6'], X['zsk6']], -1)
        ts.A6 = A['A6']
        ts.hk[24][:, 6 * p['J']:6 * jend, 0] = days[:, p['J']:jend].reshape(B, -1).float()
        for j in range(p['J'], jend):
            G.derive_upper(j)
            for typ, ids in (('K1', [j]), ('K2a', [2 * j, 2 * j + 1]), ('K2b', [2 * j, 2 * j + 1])):
                for i in ids:
                    G.k_split(typ, i)
        dm = ts.hk[24][..., 0]
        s = torch.where(dm > self.med[y], 1., -1.)
        run, c = torch.zeros_like(dm), torch.zeros(B, device=dev)
        for j in range(6 * jend):
            c = torch.where((torch.sign(c) == s[:, j]) & (j > 0), c + s[:, j], s[:, j])
            run[:, j] = c
        ts.run = run.clamp(-30, 30) / 10
        self._t('top', T0)
        T0 = time.time()
        c3, d0, d1 = A['c3'], p['S'], min(D + la['S'], 366)
        if d0 < d1:
            c3[:, 8 * d0:8 * d1] = self.states(r, d0, d1, dm, six, c3[:, 8 * d0 - 1] if d0 else torch.zeros(B, device=dev))
        set_c3(ts, c3)
        self._t('state', T0)
        T0 = time.time()
        for s_ in (3, 4, 5):
            kp = SPL[s_][1]
            for i in range(p[f'W{s_}'] * 24 // kp, min((D + la[f'W{s_}']) * 24 // kp, n_of(kp, H))):
                G.cur_blk = int(np.searchsorted(BSEG, min(i * kp // 144, 60), side='right') - 1)
                G.cur = (i * kp // 144, i if s_ == 5 else None)
                m0 = G.mdead_row[:, s_ - 3].clone()
                G.w_split4(s_, i)
                A[f'd{s_}'][:, i] = (G.mdead_row[:, s_ - 3] - m0).float()
                G.k_split(f'K{s_}', i)
        for i in range(p['A6'] * 4, min((D + la['A6']) * 4, H // 6)):
            G.cur = (i * 6 // 144, None)
            _, ts.A6[:, i] = G.low_draw('A6', i)
        self._t('low', T0)
        T0 = time.time()
        h1 = min((D + la['DF']) * 24, H)
        if p['DF'] * 24 < h1:
            self.df2(p['DF'] * 24, h1, min((D + la['W5']) * 24, H), A, ts, y)
        self._t('df', T0)
        low = (A['v'] < CALM) & (torch.arange(H, device=dev)[None] < 24 * self.ndy[y][:, None])
        Cg = low[:, a * 144:e * 144].sum(1).double()
        back = b > 0 and p['DF'] < 6 * a
        Cp = low[:, int(BSEG[b - 1]) * 144:a * 144].sum(1).double() if back else None
        q0 = min(p['W3'], 6 * a)
        dead = torch.stack([A[f'd{s}'][:, q0 * k:D * k].sum(1) for s, k in ((3, 1), (4, 2), (5, 4))], 1)
        self.natt += B
        self.days_drawn += B * (D - min(p['DF'], D))
        return A, Cg, Cp, dead, fail

    def df2(self, h0n, h1n, hk, A, ts, y):
        """hours [h0n, h1n) drawn, the segment before h0n held at its accepted values, skeleton known to hour hk."""
        from b1.b2_df import cond2
        st, B = self.st, len(y)
        s0, s1 = max(h0n // 144 - 1, 0), min(-(-hk // 144), N6)
        know = hk // 3
        kn = torch.zeros(B, N6, 6, device=dev)
        V3, E3, C3 = (ts.hk[3][..., k].double() for k in range(3))
        for w0 in range(s0 // 4 * 4, s1, 4):
            p, q = w0 * 48, min((w0 + 4) * 48, know)
            x = V3[:, p:q]
            d = x.reshape(B, -1, 8).mean(2)
            f = torch.stack([d.mean(1), d.std(1, unbiased=False), *torch.quantile(x, torch.tensor([.1, .25, .5], dtype=torch.float64, device=dev), dim=1),
                             E3[:, p:q].sum(1) / C3[:, p:q].sum(1).clamp_min(1e-9)], 1)
            f = (f - torch.as_tensor(st.kn_mu, device=dev)) / torch.as_tensor(st.kn_sd, device=dev)
            kn[:, w0:w0 + 4] = f.float()[:, None]
        h0, hw = s0 * 144, (s1 - s0) * 144
        sl = SimpleNamespace(hk={K: ts.hk[K][:, h0 // K:(h0 + hw) // K] for K in (24, 12, 6, 3)}, doya=ts.doya[:, h0:], hoda=ts.hoda[:, h0:],
                             knob=kn[:, s0:], A6=ts.A6[:, h0 // 6:])
        cs = self.cs[y]
        cond = cond2(sl, G13.data()['D']['a6'], cs[:, h0:h0 + hw])[..., :hk - h0]
        for k in range(0, B, DFB):
            z = slice(k, k + DFB)
            d, dk = sample_x(self.M.df, cond[z], cs[z, h0:hk], self.M.sd, A['x'][z, :, h0:hk], G13.DFSTEPS, A['x0'][z, :, h0:h0n] if h0n > h0 else None)
            a_, b_ = h0n - h0, h1n - h0
            A['x0'][z, 0, h0n:h1n], A['x0'][z, 1, h0n:h1n] = d[:, a_:b_] / self.M.sd[0], dk[:, a_:b_] / self.M.sd[1]
            X = ts.hk[3][z, h0n // 3:h1n // 3]
            k3 = torch.where(X[..., 2] > 0, X[..., 1] / X[..., 2].clamp_min(1e-6), torch.zeros_like(X[..., 1])).repeat_interleave(3, 1)
            A['v'][z, h0n:h1n] = X[..., 0].repeat_interleave(3, 1) * (1 + d[:, a_:b_])
            A['ghi'][z, h0n:h1n] = k3 * (1 + dk[:, a_:b_]) * cs[z, h0n:h1n]

    # ---------------------------------------------------- one pass over the year for the current rows
    def year_pass(self):
        Cs, N = self.Cs, self.N
        L = self.log = dict(tries=np.zeros((N, NBLK), int), ok=np.zeros((N, NBLK), bool), first=np.zeros((N, NBLK)), first_ok=np.zeros((N, NBLK), bool),
                            fail_block=np.zeros((N, NBLK), int), fail_cum=np.zeros((N, NBLK), int), fail_both=np.zeros((N, NBLK), int),
                            dead_all=np.zeros((N, NBLK, 3)), fb=np.zeros((N, NBLK), bool), prev_redrawn=np.zeros((N, NBLK), int), days=np.zeros((N, NBLK), int))
        for b in range(NBLK):
            self.base = {k: v.clone() for k, v in self.A.items()}
            Cg0 = self.Cgen.clone()
            self.cum0 = (self.Cgen[:, :b] - Cs[:, :b]).sum(1)
            pend, tried = torch.arange(N, device=dev), 0
            best = torch.full((N,), float('inf'), dtype=torch.float64, device=dev)
            while len(pend):
                mode = 'cont' if b > 0 and tried == 0 else self.o['mode']
                kmax = min(KMAX, TRYMAX - tried)
                if mode == 'cont':
                    k = 1
                else:
                    k = max(1, min(kmax, SLOTS // len(pend)))
                    if self.o['fb'] and b > 0:
                        if tried <= NFB:
                            k = min(k, NFB + 1 - tried)
                        else:
                            mode = 'R-top'
                            L['fb'][pend.cpu().numpy(), b] = True
                p = self.starts(b, mode)
                nday = 6 * int(BSEG[b + 1]) - min(p['DF'], 6 * int(BSEG[b + 1]))
                left, per = [], max(1, SLOTS // k)
                for q in range(0, len(pend), per):
                    rr = pend[q:q + per]
                    r = rr.repeat_interleave(k)
                    A, Cg, Cp, dead, fl = self.attempt(b, r, mode)
                    self.fails += fl
                    tb, tc = self.tol(b, r)
                    eb = (Cg - Cs[r, b]).abs()
                    ec = self.cum0[r] + Cg - Cs[r, b]
                    if Cp is not None:
                        ep = (Cp - Cs[r, b - 1]).abs()
                        eb = torch.maximum(eb, ep)
                        ec = ec + Cp - Cg0[r, b - 1]
                    ec = ec.abs()
                    fb_, fc = eb > tb, ec > tc
                    good = (~fb_ & ~fc).view(-1, k)
                    crit = torch.maximum(eb / tb, ec / tc).view(-1, k)
                    anyg = good.any(1)
                    s = torch.where(anyg, good.float().argmax(1), crit.argmin(1))
                    sl = torch.arange(len(rr), device=dev) * k + s
                    val = crit.gather(1, s[:, None]).squeeze(1)
                    upd = anyg | (val < best[rr])
                    best[rr] = torch.where(upd, val, best[rr])
                    if upd.any():
                        for kk, t in self.A.items():
                            t[rr[upd]] = A[kk][sl[upd]]
                        self.Cgen[rr[upd], b] = Cg[sl[upd]]
                        U = rr[upd].cpu().numpy()
                        if b:
                            if Cp is not None:
                                self.Cgen[rr[upd], b - 1] = Cp[sl[upd]]
                                L['ok'][U, b - 1] = ((Cp - Cs[r, b - 1]).abs() <= tb)[sl[upd]].cpu().numpy()
                            elif tried:
                                self.Cgen[rr[upd], b - 1] = Cg0[rr[upd], b - 1]
                    used = torch.where(anyg, s + 1, torch.full_like(s, k))
                    n = torch.arange(k, device=dev)[None] < used[:, None]
                    R, un = rr.cpu().numpy(), used.cpu().numpy()
                    if tried == 0:
                        L['first'][R, b], L['first_ok'][R, b] = Cg.view(-1, k)[:, 0].cpu().numpy(), good[:, 0].cpu().numpy()
                    L['tries'][R, b] += un
                    L['days'][R, b] += un * nday
                    if Cp is not None:
                        L['prev_redrawn'][R, b] += un
                    L['dead_all'][R, b] += (dead.view(-1, k, 3) * n[..., None]).sum(1).cpu().numpy()
                    L['ok'][R, b] = anyg.cpu().numpy()
                    for nm, m in (('fail_block', fb_ & ~fc), ('fail_cum', fc & ~fb_), ('fail_both', fb_ & fc)):
                        L[nm][R, b] += (m.view(-1, k) & n).sum(1).cpu().numpy()
                    left.append(rr[~anyg])
                    del A
                tried += k
                pend = torch.cat(left)
                if tried >= TRYMAX:
                    break
            print(f'block {b} {time.time() - self.t0:.0f}s tries mean {L["tries"][:, b].mean():.2f} max {L["tries"][:, b].max()} first_ok {L["first_ok"][:, b].mean():.3f}',
                  f'not passed {int((~L["ok"][:, b]).sum())}/{N} fallback {int(L["fb"][:, b].sum())} attempts {self.natt}', {k: round(v) for k, v in self.sec.items()}, flush=True)
        L['dead'] = np.stack([np.stack([self.A[f'd{s}'][:, BSEG[b] * 6 * k:BSEG[b + 1] * 6 * k].sum(1).cpu().numpy() for s, k in ((3, 1), (4, 2), (5, 4))], 1) for b in range(NBLK)], 1)
        self.dead = torch.tensor(L['dead'].sum(1), device=dev)

    def rows(self, i):
        """reset to source rows i (indices into the full list of rows)."""
        self.yi = self.yi0[i]
        self.N = len(i)
        for nm in ('F', ):
            self.F = {k: v[i] for k, v in self.F0.items()}
        self.W = [w[i] for w in self.W0]
        self.A = {k: v[i].clone() for k, v in self.A0.items()}
        self.Cs = self.Csrc[self.yi]
        self.Cgen = torch.zeros(self.N, NBLK, dtype=torch.float64, device=dev)

    def run(self):
        self.t0, self.fails, self.days_drawn, self.pw = time.time(), 0, 0, []
        if self.o['cum'] != 'year':
            self.year_pass()
            return self
        # whole year again until the annual calm is within 2 %
        N, self.yi0, self.F0, self.W0 = self.N, self.yi, self.F, self.W
        Cf, tot = self.Csrc[self.yi0], self.Csrc[self.yi0].sum(1)
        out, best, tries, first = None, torch.full((N,), float('inf'), dtype=torch.float64, device=dev), np.zeros(N, int), None
        pend, t = torch.arange(N, device=dev), 0
        allday, okY, att = np.zeros(N), np.zeros(N, bool), dict(e=[], lull=[], n48=[], rmse=[], ok=[], row=[])
        while len(pend) and t < YMAX:
            k = 1 if t == 0 else max(1, min(YMAX - t, 8, 336 // len(pend)))
            i = pend.repeat_interleave(k)
            self.rows(i)
            self.year_pass()
            e = (self.Cgen.sum(1) / tot[i] - 1)
            good = (e.abs() <= .02).view(-1, k)
            anyg = good.any(1)
            s = torch.where(anyg, good.float().argmax(1), e.abs().view(-1, k).argmin(1))
            sl = torch.arange(len(pend), device=dev) * k + s
            val = e.abs()[sl]
            upd = anyg | (val < best[pend])
            used = torch.where(anyg, s + 1, torch.full_like(s, k))
            n = (torch.arange(k, device=dev)[None] < used[:, None]).view(-1).cpu().numpy()
            allday += np.bincount(i.cpu().numpy()[n], self.log['days'].sum(1)[n], N)
            # every complete year that was looked at (selection effect)
            v, nd = self.A['v'].cpu().numpy(), self.ndy[self.yi].cpu().numpy()
            from b1.evaluate import runs
            for x in np.nonzero(n)[0]:
                a, b = runs(v[x, :nd[x] * 24] < CALM)
                ln = b - a
                att['e'].append(float(e[x])), att['lull'].append(int(ln.max())), att['n48'].append(int((ln >= 48).sum())), att['row'].append(int(i[x]))
                att['rmse'].append(float((self.Cgen[x] - self.Cs[x]).pow(2).mean().sqrt())), att['ok'].append(bool(abs(float(e[x])) <= .02))
            if out is None:
                out = dict(A={k_: v_.clone() for k_, v_ in self.A.items()}, log={k_: v_.copy() for k_, v_ in self.log.items()}, C=self.Cgen.clone())
                first = self.log['first_ok'].copy(), good[:, 0].cpu().numpy()
            else:
                U, V = pend[upd], sl[upd]
                for k_, t_ in out['A'].items():
                    t_[U] = self.A[k_][V]
                out['C'][U] = self.Cgen[V]
                for k_, x in out['log'].items():
                    x[U.cpu().numpy()] = self.log[k_][V.cpu().numpy()]
            best[pend] = torch.where(upd, val, best[pend])
            tries[pend.cpu().numpy()] += used.cpu().numpy()
            okY[pend[anyg].cpu().numpy()] = True
            t += k
            pend = pend[~anyg]
            print(f'year round: tries so far {t} left {len(pend)} {time.time() - self.t0:.0f}s', flush=True)
        self.rows(torch.arange(N, device=dev))
        self.A, self.Cgen, self.log = out['A'], out['C'], out['log']
        self.log.update(ytries=tries, yok=okY, ydays=allday, yfirst_ok=first[1])
        self.att = att
        self.dead = torch.tensor(self.log['dead'].sum(1), device=dev)
        return self


def run_col(col, seed, grps):
    path = lambda g: f'{GDIR}/FULL_{col}_s{seed}_{g}'
    grps = [g for g in grps if not os.path.exists(f'{path(g)}.json')]
    os.makedirs(GDIR, exist_ok=True)
    for ns in sorted({groups(g)[1] for g in grps}):
        t0 = time.time()
        gg = [g for g in grps if groups(g)[1] == ns]
        ys = [y for g in gg for y in groups(g)[0]]
        torch.manual_seed(7 + 1000 * seed)
        K = Re(col, seed, ys, ns, 7 + 1000 * seed + (100000 + 1000 * ys[0] if gg[0].startswith('y') else 0)).run()
        A, o, N_ = K.A, 0, lambda x: x.cpu().numpy()
        nd, c3 = N_(K.ndy[K.yi]), N_(A['c3'])
        for g in gg:
            yy = groups(g)[0]
            s = slice(o, o + len(yy) * ns)
            o = s.stop
            Z = dict(v=N_(A['v'][s]), V144=N_(A['six'][s, :, 0]).astype(np.float32), V24=N_(A['hk24'][s, :, 0]), V3=N_(A['hk3'][s, :, 0]),
                     S6=N_(A['six'][s, :, 1]).astype(np.float32), K6=N_(A['six'][s, :, 2]).astype(np.float32), SK6=N_(A['six'][s, :, 3]).astype(np.float32),
                     c3=c3[s].astype(np.int8), A6=N_(A['A6'][s]), mdead_row=N_(K.dead[s]), Cgen=N_(K.Cgen[s]), Csrc=N_(K.Cs[s]),
                     M_b=np.stack([[c3[r, S.ST.B3[b]:min(S.ST.B3[b + 1], nd[r] * 8)].sum() for b in range(NBLK)] for r in range(s.start, s.stop)]),
                     years=np.array(yy), nsamp=ns, ndays=nd[s][::ns], **{f'L_{k}': v[s] for k, v in K.log.items()})
            if not g.startswith('y'):
                Z['ghi'] = N_(A['ghi'][s])
            low = (Z['v'] < CALM) & (np.arange(H)[None] < 24 * nd[s][:, None])
            C = np.stack([low[:, BSEG[b] * 144:BSEG[b + 1] * 144].sum(1) for b in range(NBLK)], 1)
            assert np.isfinite(Z['v']).all() and np.array_equal(C, Z['Cgen']), 'calm bookkeeping'
            if hasattr(K, 'att'):
                m = [k for k, r in enumerate(K.att['row']) if s.start <= r < s.stop]
                Z.update({f'Y_{k}': np.array(v)[m] for k, v in K.att.items()})
            np.savez(f'{path(g)}.tmp.npz', **Z)
            os.replace(f'{path(g)}.tmp.npz', f'{path(g)}.npz')
            json.dump(dict(col=col, seed=seed, group=g, years=yy, nsamp=ns, solver_fails=K.fails, attempts_batch=K.natt, days_drawn=K.days_drawn, rows_batch=K.N, slots=SLOTS,
                           pw=np.mean(K.pw, 0).tolist() if K.pw else None, sec=dict(K.sec, total=time.time() - t0)), open(f'{path(g)}.json', 'w'), indent=1)
        print(col, seed, gg, 'done', f'{time.time() - t0:.0f}s', 'attempts', K.natt, 'solver fails', K.fails, flush=True)


def free(base, seed, grps):
    """whole-year passes of B15's code with TopJ-ctx: J-A / J-K (real 6-d quantities) and M-A (months only, calm condition on)."""
    os.makedirs(GDIR, exist_ok=True)
    k, b = base.split('-')
    lj, bj, cf, sM, sJ = GEN.load_net, GEN.build_J, GEN.cfg, GEN.sample_M, GEN.sample_J
    GEN.GDIR, GEN.group_years, GEN.build_J = GDIR, groups, build_Jc
    GEN.load_net = lambda p, d: load_ctx(f'{CDIR}/J_{b}_s{seed}.pt', d) if os.path.basename(p).startswith('J_') else lj(p, d)
    GEN.cfg = lambda c: cf(base)
    if k == 'M':
        GEN.sample_M = lambda net, S_, calm, gen: sM(net, S_, True, gen)
        GEN.sample_J = lambda net, st, six, S_, calm, gen, W=None: sJ(net, st, six, S_, True, gen, W)
    for g in grps:
        GEN.run('FULL', 's0-ctx-A' if k == 'M' else f'{base}-ctx', seed, g)


if __name__ == '__main__':
    c, col, seed, gr = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(',')
    (run_col if c == 'run' else free)(col, seed, gr)
