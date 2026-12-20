"""B4 generation: B3 down pass with lookahead weighting (Ctrl-G style), jump bounds, B4-C / B4-Cg heads.

Passes: top (6 d -> 1 d, 64 TopNet candidate sets per segment, self-normalised importance weights), W3 (1 d -> 12 h),
W4 (12 h -> 6 h): 32 coarse bins weighted (child means from the median fine bin), fine drawn as usual;
W5 (6 h -> 3 h): all 32 x 32 (coarse, fine) pairs weighted, block score exact.
P(token) = P(block score = T_b | generated, token): left (already split children, child level) (*) candidate children
(*) right (unsplit parents, parent level), evaluated at T_b. Lookahead backends: LookMLP (q_K + independent
convolution) and LookHMM (HMM forward / backward DP with running sums; top-level right side still q_6d)."""
import math

import numpy as np
import torch

from b1.b3_gen import Gen3
from b1.b3core import LI, NB, SPLIT3, TI_TOP, build3, build_top, rbase, top_days
from b1.b4core import BSEG, NBLK, NINF, PARENT, GROUP, SMAX3, block_range, lconv, ldelta, lgather, lgauss, ltrunc, qfeat
from b1.core import SPL, children, n_of

TOPSET = {'T1', 'T2', 'T3', 'T4', 'S5'}
WIND = TOPSET | {'W3', 'W4', 'W5'}
PASSK = {'top': (144, 24), 'W3': (24, 12), 'W4': (12, 6), 'W5': (6, 3)}
BLK6 = np.searchsorted(BSEG, np.arange(61), side='right') - 1
NCAND = 64


def group_of(typ):
    if typ in TOPSET:
        return 'TOP'
    if typ in ('W3', 'W4', 'W5', 'A6'):
        return typ
    return 'K'


class LookMLP:
    def __init__(self, g, qn):
        self.g, self.qn = g, qn

    # ---------------------------------------------------- per-segment distributions
    def qd(self, K, v, l, r, idx):
        doy, hod, m6, s6, _, _ = self.g.ctxK(K, idx)
        lp = self.qn[K].dist(qfeat(K, v.double(), l.double(), r.double(), doy, hod, m6, s6))
        if K <= 24:
            ok = self.g.in_cal(K, idx)
            d0 = torch.full_like(lp, NINF)
            d0[..., 0] = 0.
            lp = torch.where(ok[..., None], lp, d0)
        return lp

    def parent_vals(self, Kp, a, e):
        """values, left, right (rule) of parents a..e-1 (all known)."""
        hk = self.g.ts.hk
        V = hk[Kp][..., 0]
        n = V.shape[1]
        k = torch.arange(a, e, device=self.g.dev)
        v = V[:, a:e]
        l = torch.where(k > 0, V[:, (k - 1).clamp(min=0)], v)
        nxt = k + 1 < n
        same = nxt & ((k + 1) % GROUP[Kp] != 0)
        r = v.clone()
        r = torch.where(same, V[:, (k + 1).clamp(max=n - 1)], r)
        if PARENT[Kp] is not None:
            P = PARENT[Kp]
            VP = hk[P][..., 0]
            r = torch.where(nxt & ~same, VP[:, ((k + 1) * Kp // P).clamp(max=VP.shape[1] - 1)], r)
        return v, l, r, k[None].expand(v.shape[0], -1)

    def child_ctx(self, vals, left0, rightN):
        cv = lambda z: z.to(vals.dtype)[:, None, None].expand(*vals.shape[:2], 1)
        l = torch.cat([(vals[..., :1] if left0 is None else cv(left0)), vals[..., :-1]], -1)
        r = torch.cat([vals[..., 1:], (vals[..., -1:] if rightN is None else cv(rightN))], -1)
        return l, r

    # ---------------------------------------------------- block bookkeeping
    def begin(self, kind, blk, T):
        g = self.g
        Kp, Kc = PASSK[kind]
        a, e = block_range(Kp, blk)
        self.kind, self.blk, self.a0, self.n = kind, blk, a, e - a
        self.T = T[:, blk].long()
        self.smax = int(self.T.max()) + 1
        self.R = self.right_list(kind, Kp, a, e)
        self.L = ldelta((g.B,), g.dev)
        sp, sc = getattr(self.qn.get(Kp), 'sigma', 0.), (getattr(self.qn.get(Kc), 'sigma', 0.) if Kc in self.qn else 0.)
        self.sig = (sp, sc)

    def right_list(self, kind, Kp, a, e):
        v, l, r, k = self.parent_vals(Kp, a, e)
        D = self.qd(Kp, v, l, r, k)
        R = [None] * (self.n + 1)
        R[self.n] = ldelta((self.g.B,), self.g.dev)
        for j in range(self.n - 1, -1, -1):
            R[j] = ltrunc(lconv(R[j + 1], D[:, j]), self.smax)
        return R

    def right(self, i):
        """distribution of the right side after parent i (absolute index), widened if sigma > 0."""
        k = i - self.a0 + 1
        R = self.R[k]
        sp, sc = self.sig
        fr = (self.n - k) / self.n
        s2 = sp ** 2 * fr + sc ** 2 * (k / self.n)
        if s2 > 0 and R.shape[-1] > 0:
            kern, w = lgauss(math.sqrt(s2), self.g.dev)
            Rw = lconv(R, kern.expand(R.shape[0], -1))
            R = Rw[:, w:w + min(R.shape[-1] + w, self.smax)]
            R = R - torch.logsumexp(R, -1, keepdim=True)
        return R

    def left_cand(self, Kc, i0, vals, left0, rightN):
        """(B, C, S) left-sum distribution after appending the candidate children."""
        l, r = self.child_ctx(vals, left0, rightN)
        idx = i0 + torch.arange(vals.shape[-1], device=self.g.dev)
        D = self.qd(Kc, vals, l, r, idx.expand_as(vals))
        acc = self.L[:, None]
        for k in range(vals.shape[-1]):
            acc = ltrunc(lconv(acc, D[:, :, k]), self.smax)
        return acc

    def cand(self, i, Kc, i0, vals, left0, rightN):
        acc = self.left_cand(Kc, i0, vals, left0, rightN)
        R = self.right(i)
        S = acc.shape[-1]
        Rg = lgather(R, self.T[:, None] - torch.arange(S, device=self.g.dev)[None])
        return torch.logsumexp(acc + Rg[:, None], -1)

    def push(self, Kc, i0, vals, left0, rightN):
        self.L = self.left_cand(Kc, i0, vals, left0, rightN)[:, 0]


class LookHMM(LookMLP):
    def __init__(self, g, qn, hm):
        super().__init__(g, qn)
        self.hm = hm
        self.fpar, self.fch = {}, {}

    def hx(self, K, v, idx):
        doy, _, m6, s6, pos, sea = self.g.ctxK(K, idx)
        h = self.hm[K]
        c = h.cov(pos, doy, m6, s6) if hasattr(h, 'cov') else h.ctx(pos, sea)
        return h, c, h.xbin(v), self.g.in_cal(K, idx)

    @staticmethod
    def sel(c, x, k):
        """segment k of the context: index tensor (old HMM) or covariates (HMM+, trailing feature dim)."""
        return c[..., k] if c.dim() == x.dim() else c[..., k, :]

    def begin(self, kind, blk, T):
        super().begin(kind, blk, T)
        Kp, Kc = PASSK[kind]
        self.sig = (0., 0.)
        f = self.fch.get(kind)
        self.A = None if f is None else f[..., None]
        self.Afirst = f is None

    def right_list(self, kind, Kp, a, e):
        if kind == 'top':
            return super().right_list(kind, Kp, a, e)
        v, _, _, k = self.parent_vals(Kp, a, e)
        h, c, x, ok = self.hx(Kp, v, k)
        R, post = h.right_sums(self.fpar.get(kind), c, x, self.smax, ok)
        self.fpar[kind] = post[-1]
        return R

    def left_cand(self, Kc, i0, vals, left0, rightN):
        idx = (i0 + torch.arange(vals.shape[-1], device=self.g.dev)).expand_as(vals)
        h, c, x, ok = self.hx(Kc, vals, idx)
        A = self.A
        if A is not None:
            A = A[:, None].expand(-1, vals.shape[1], -1, -1)
        for k in range(vals.shape[-1]):
            A = h.append(A, self.sel(c, x, k), x[..., k], self.smax, ok[..., k])
        return A

    def cand(self, i, Kc, i0, vals, left0, rightN):
        A = self.left_cand(Kc, i0, vals, left0, rightN)
        acc = torch.logsumexp(A, -2)
        R = self.right(i)
        Rg = lgather(R, self.T[:, None] - torch.arange(acc.shape[-1], device=self.g.dev)[None])
        return torch.logsumexp(acc + Rg[:, None], -1)

    def push(self, Kc, i0, vals, left0, rightN):
        self.A = self.left_cand(Kc, i0, vals, left0, rightN)[:, 0]
        idx = (i0 + torch.arange(vals.shape[-1], device=self.g.dev)).expand_as(vals)
        h, c, x, _ = self.hx(Kc, vals, idx)
        f = self.fch.get(self.kind)
        for k in range(vals.shape[-1]):
            f = h.filt(f, self.sel(c, x, k)[:, 0], x[:, 0, k])
        self.fch[self.kind] = f


class Gen4(Gen3):
    def __init__(self, top, low, bins, a6, st, seqs, nsamp, dev, seed, sc, T, qn, look=None, wl=(), jump=None,
                 endonly=False, C=None, cfg_w=1.0):
        super().__init__(top, low, bins, a6, st, seqs, nsamp, 'B3', dev, seed)
        self.sc, self.T, self.qn = sc, T.to(dev), qn
        self.look, self.wl, self.jump, self.endonly, self.C, self.cfg_w = look, set(wl), jump, endonly, C, cfg_w
        Hm = self.ts.doya.shape[1]
        mon = np.stack([(q['t0'] + np.arange(Hm)).astype('datetime64[M]').astype(np.int64) % 12 + 1 for q in self.rep])
        sea = np.vectorize({12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}.get)(mon)
        self.sea = torch.tensor(sea, device=dev)
        k3 = torch.arange(Hm // 3, device=dev)
        self.ctx3 = self.sea[:, 3 * k3 + 1] * 8 + k3 % 8
        self.nd = torch.tensor([q['ndays'] for q in self.rep], device=dev)
        self.cal3 = k3[None] < 8 * self.nd[:, None]          # calendar-year 3 h segments (padding day scores 0)
        self.cur = (0, None)
        self.lex = torch.zeros(self.B, device=dev)
        self.wst = {}
        self.ess = []
        self.Tq = []
        self.dist_kl = {}
        self.cur_blk = 0
        self.dead_blk = torch.zeros(self.B, NBLK, device=dev)

    # ------------------------------------------------------------ context
    def ctxK(self, K, idx):
        """idx (B, ...) absolute segment index at level K -> doy, hod, m6, s6, pos, season (same shape)."""
        ts = self.ts
        B = self.B
        sh = idx.shape
        ctr = (idx * K + K // 2).reshape(B, -1).clamp(max=ts.doya.shape[1] - 1)
        doy = ts.doya.gather(1, ctr).reshape(sh).double()
        hod = (2 * math.pi * (ctr % 24) / 24).reshape(sh).double()
        seg = torch.div(ctr, 144, rounding_mode='floor').clamp(max=ts.m6raw.shape[1] - 1)
        m6 = ts.m6raw.gather(1, seg).reshape(sh).double()
        s6 = ts.s6raw.gather(1, seg).reshape(sh).double()
        pos = (torch.div(ctr % 24, K, rounding_mode='floor') if K < 24 else torch.zeros_like(ctr)).reshape(sh)
        sea = self.sea.gather(1, ctr).reshape(sh)
        return doy, hod, m6, s6, pos, sea

    def in_cal(self, K, idx):
        """segment (level K <= 24, absolute index idx (B, ...)) lies inside the calendar year."""
        sh = idx.shape
        return (idx.reshape(self.B, -1) * K < 24 * self.nd[:, None]).reshape(sh)

    # ------------------------------------------------------------ network heads (B3 / B4-C / B4-Cg)
    def extra(self, rows, j6, i6h=None):
        blk = int(BLK6[min(j6, 60)])
        Tb = self.T[rows, blk]
        n3 = 48 * (BSEG[blk + 1] - BSEG[blk])
        x = torch.zeros(len(rows), 3, device=self.dev)
        x[:, 0] = Tb / (SMAX3 * n3)
        if i6h is not None:
            e3 = 48 * BSEG[blk + 1]
            x[:, 1] = (Tb - self.lex[rows]) / (SMAX3 * (e3 - 2 * i6h))
            x[:, 2] = 1.
        return x

    def head(self, typ, toks, rows):
        x, role, m, cond = toks
        tid = torch.full((len(rows),), (TI_TOP if typ in TOPSET else LI)[typ], device=self.dev)
        if self.C is None:
            net = self.top if typ in TOPSET else self.low
            hq = net.trunk(x, role, m, cond, tid)
            return net, hq, net.head_c(hq)
        net = self.C[group_of(typ)]
        j6, i6h = self.cur
        ex = self.extra(rows, j6, i6h if typ == 'W5' else None)
        hq = net.trunk(x, role, m, net.ext(cond, ex), tid)
        lc = torch.log_softmax(net.head_c(hq), -1)
        if self.cfg_w != 1.0 and typ in WIND:
            hu = net.trunk(x, role, m, net.ext(cond, ex, torch.ones(len(rows), dtype=torch.bool, device=self.dev)), tid)
            lu = torch.log_softmax(net.head_c(hu), -1)
            lw = lu + self.cfg_w * (lc - lu)
            st = self.dist_kl.setdefault(typ, [0., 0])
            pw = torch.softmax(lw, -1)
            st[0] += float((pw * (torch.log_softmax(lw, -1) - lc)).sum())
            st[1] += len(rows)
            lc = lw
        return net, hq, lc

    def sample(self, net, toks, typ, tid, ncls=None):
        _, hq, lc = self.head(typ, toks, self.bb)
        net = self.C[group_of(typ)] if self.C is not None else net
        if ncls is not None:
            lc = lc.masked_fill(torch.arange(NB, device=self.dev)[None] >= ncls[:, None], -1e9)
        pc = torch.softmax(lc, -1)
        c = torch.multinomial(pc, 1, generator=self.gen).squeeze(1)
        f = torch.multinomial(torch.softmax(net.fine(hq, c), -1), 1, generator=self.gen).squeeze(1)
        v = self.mid[typ][c, f] if typ in self.mid else None
        return c, v

    def net_of(self, typ):
        if self.C is not None:
            return self.C[group_of(typ)]
        return self.top if typ in TOPSET else self.low

    # ------------------------------------------------------------ weighted choice
    def choose(self, lvl, lp, logw=None, exc=None, dev_=None):
        """lp (B, C) model log-probs; logw (B, C) log P(target) or None; exc (B, C) jump excess (> 0 excluded) or None;
        dev_ (B, C) deviation for dead ends. Returns index (B,)."""
        st = self.wst.setdefault(lvl, dict(n=0, dead=0, jfail=0, excl=0., excl_mass=0., kl=0.))
        B, C = lp.shape
        valid = torch.ones_like(lp, dtype=torch.bool)
        forced = torch.full((B,), -1, dtype=torch.long, device=self.dev)
        if exc is not None:
            valid = exc <= 0
            none = ~valid.any(1)
            st['jfail'] += int(none.sum())
            st['excl'] += float((~valid).float().mean(1).sum())
            st['excl_mass'] += float((lp.exp() * (~valid)).sum())
            forced = torch.where(none, exc.argmin(1), forced)
        tot = lp + (logw if logw is not None else 0.)
        tot = tot.masked_fill(~valid, NINF)
        dead = ~torch.isfinite(tot).any(1) & (forced < 0)
        st['dead'] += int(dead.sum())
        self.dead_blk[:, self.cur_blk] += dead.float()
        if dead.any():
            if dev_ is not None:
                fb = dev_.masked_fill(~valid, float('inf')).argmin(1)
            else:
                fb = lp.masked_fill(~valid, NINF).argmax(1)
            forced = torch.where(dead, fb, forced)
        ok = forced < 0
        safe = torch.where(ok[:, None], tot, torch.zeros_like(tot))
        p = torch.softmax(safe, -1)
        idx = torch.multinomial(p, 1, generator=self.gen).squeeze(1)
        lpn = lp - torch.logsumexp(lp, -1, keepdim=True)
        kl = (p * (torch.log(p.clamp_min(1e-300)) - lpn)).sum(1)
        st['kl'] += float(kl[ok].sum())
        st['n'] += B
        if lvl == 'top':
            self.ess += (1 / (p ** 2).sum(1))[ok].tolist()
        return torch.where(ok, idx, forced)

    # ------------------------------------------------------------ top level
    def top_cands(self, j):
        ts, B, K = self.ts, self.B, NCAND
        rows = self.bb.repeat_interleave(K)
        N = len(rows)
        jj = torch.full((N,), j, device=self.dev)
        tau = torch.zeros(N, 4, device=self.dev)
        sig = torch.zeros(N, device=self.dev)
        days = torch.zeros(N, 6, device=self.dev)
        todo = torch.ones(N, dtype=torch.bool, device=self.dev)
        for tries in range(20):
            for k in range(5):
                typ = f'T{k + 1}' if k < 4 else 'S5'
                x, role, m, cond = build_top(ts, typ, rows, jj)
                x[:, 0, 0:4] = tau * (torch.arange(4, device=self.dev) < k).float()
                net, hq, lc = self.head(typ, (x, role, m, cond), rows)
                if typ == 'S5':
                    lc = lc.masked_fill(torch.arange(NB, device=self.dev)[None] >= 2, -1e9)
                c = torch.multinomial(torch.softmax(lc, -1), 1, generator=self.gen).squeeze(1)
                if typ == 'S5':
                    sig = torch.where(todo, 2. * c - 1, sig)
                else:
                    f = torch.multinomial(torch.softmax(net.fine(hq, c), -1), 1, generator=self.gen).squeeze(1)
                    tau[:, k] = torch.where(todo, self.mid[typ][c, f], tau[:, k])
            dc = top_days(ts.m6raw[rows, j], ts.SS[rows, j], tau, sig, ts.g[rows, j])
            neg = (dc < 0).any(1)
            ok = todo & ~neg
            days = torch.where(ok[:, None], dc, days)
            self.stats['neg_rows'] += int((todo & neg).sum())
            todo = todo & neg
            if not todo.any():
                break
        if todo.any():
            self.stats['neg_fail'] += int(todo.sum())
            days = torch.where(todo[:, None], ts.m6raw[rows, j][:, None].expand(-1, 6), days)
        return tau.view(B, K, 4), sig.view(B, K), days.view(B, K, 6)

    def top_unit4(self, j):
        ts = self.ts
        self.cur = (j, None)
        if not ('top' in self.wl or self.jump):
            return self.top_unit(j)
        self.stats['units'] += 1
        tau, sig, days = self.top_cands(j)
        left0 = ts.hk[24][:, 6 * j - 1, 0] if j > 0 else None
        rightN = ts.m6raw[:, j + 1] if j + 1 < self.n6 else None
        logw = exc = None
        if 'top' in self.wl:
            logw = self.look.cand(j, 24, 6 * j, days.double(), left0, rightN)
        if self.jump:
            dd = days if left0 is None else torch.cat([left0[:, None, None].expand(-1, NCAND, 1), days], -1)
            exc = (dd.diff(dim=-1).abs().max(-1).values - self.jump[24]).double()
        lp = torch.full((self.B, NCAND), -math.log(NCAND), dtype=torch.float64, device=self.dev)
        k = self.choose('top', lp, logw, exc)
        sel = lambda X: X[self.bb, k]
        ts.tau[:, j], ts.sig[:, j] = sel(tau), sel(sig)
        ts.hk[24][:, 6 * j:6 * j + 6, 0] = sel(days)
        self.derive_upper(j)
        if 'top' in self.wl:
            self.look.push(24, 6 * j, sel(days)[:, None].double(), left0, rightN)

    # ------------------------------------------------------------ wind splits
    def children_of(self, s, i, fb, p, r):
        f = torch.sigmoid(torch.log(fb / (1 - fb))[..., None] + r) if r.dim() > fb.dim() else torch.sigmoid(torch.log(fb / (1 - fb)) + r)
        pe = p[..., None] if r.dim() > p.dim() else p
        f = torch.where(pe > 0, f, torch.full_like(f, .5))
        return 2 * pe * f, 2 * pe * (1 - f), f

    def w_split4(self, s, i):
        ts = self.ts
        typ = f'W{s}'
        kp = SPL[s][1]
        (ka, ia), (kb, ib) = children(s, i)
        ii = torch.full((self.B,), i, device=self.dev)
        p, fb, _ = rbase(ts, kp, self.bb, ii)
        toks = build3(ts, typ, self.bb, ii, None, self.a6s)
        net, hq, lc = self.head(typ, toks, self.bb)
        lpc = torch.log_softmax(lc, -1)
        weighted = typ in self.wl
        endw = self.endonly and s == 5
        jump = self.jump is not None
        nk = ts.hk[kp].shape[1]
        left = ts.hk[ka][:, ia - 1, 0] if ia > 0 else None
        rightP = ts.hk[kp][:, i + 1, 0] if i + 1 < n_of(kp, self.H) else None
        D = self.jump[ka] if jump else None

        def excess(a, b):
            e = (a - b).abs()
            if left is not None:
                e = torch.maximum(e, (a - left.view(-1, *([1] * (a.dim() - 1)))).abs())
            return (e - D).double()

        if s == 5 and (weighted or endw or jump):
            lf = torch.log_softmax(net.head_f(hq[:, None] + net.e_c.weight[None]), -1)
            lpj = (lpc[:, :, None] + lf).reshape(self.B, -1).double()
            a, b, _ = self.children_of(s, i, fb, p, self.mid[typ].reshape(-1)[None].expand(self.B, -1))
            logw = dev_ = None
            if weighted or endw:
                sa = self.sc.s_t(a, self.ctx3[:, ia:ia + 1]) * self.cal3[:, ia:ia + 1]
                sb = self.sc.s_t(b, self.ctx3[:, ib:ib + 1]) * self.cal3[:, ib:ib + 1]
                blk = int(BLK6[i * 6 // 144])
                need = self.T[:, blk, None].long() - self.lex.long()[:, None] - sa - sb
                if weighted:
                    R = self.look.right(i)
                else:
                    e = block_range(6, blk)[1]
                    nr = e - i - 1
                    R = torch.zeros(self.B, 2 * SMAX3 * nr + 1, dtype=torch.float64, device=self.dev)
                logw = lgather(R, need)
                lo = torch.isfinite(R).float().argmax(1)
                hi = R.shape[1] - 1 - torch.isfinite(R).flip(1).float().argmax(1)
                dev_ = torch.maximum(lo[:, None] - need, need - hi[:, None]).clamp_min(0).double()
            exc = excess(a, b) if jump else None
            k = self.choose('W5', lpj, logw, exc, dev_)
            c, f = torch.div(k, NB, rounding_mode='floor'), k % NB
        elif weighted or jump:
            rmed = self.mid[typ][:, NB // 2][None].expand(self.B, -1)
            a, b, _ = self.children_of(s, i, fb, p, rmed)
            logw = None
            if weighted:
                logw = self.look.cand(i, ka, ia, torch.stack([a, b], -1).double(), left.double() if left is not None else None,
                                      rightP.double() if rightP is not None else None)
            c = self.choose(typ, lpc.double(), logw, excess(a, b) if jump else None)
            lf = torch.log_softmax(net.fine(hq, c), -1)
            if jump:
                af, bf, _ = self.children_of(s, i, fb, p, self.mid[typ][c])
                f = self.choose(typ + 'f', lf.double(), None, excess(af, bf))
            else:
                f = torch.multinomial(lf.exp(), 1, generator=self.gen).squeeze(1)
        else:
            c = torch.multinomial(torch.softmax(lpc, -1), 1, generator=self.gen).squeeze(1)
            f = torch.multinomial(torch.softmax(net.fine(hq, c), -1), 1, generator=self.gen).squeeze(1)
        r = self.mid[typ][c, f]
        a, b, f_ = self.children_of(s, i, fb, p, r)
        ts.hk[ka][:, ia, 0] = a
        ts.hk[kb][:, ib, 0] = b
        ts.hk[ka][:, ia, 3] = ts.hk[kb][:, ib, 3] = (f_ - .5).abs()
        if s == 5:
            self.lex += (self.sc.s_t(a, self.ctx3[:, ia]) * self.cal3[:, ia] + self.sc.s_t(b, self.ctx3[:, ib]) * self.cal3[:, ib]).float()
        if weighted and s < 5:
            self.look.push(ka, ia, torch.stack([a, b], -1)[:, None].double(), left.double() if left is not None else None,
                           rightP.double() if rightP is not None else None)

    # ------------------------------------------------------------ passes
    def block_quantile(self, blk):
        """mid-quantile of T_b in the block distribution from q_6d at the block start (before any split)."""
        lk = LookMLP(self, self.qn)
        a, e = block_range(144, blk)
        v, l, r, k = lk.parent_vals(144, a, e)
        D = lk.qd(144, v, l, r, k)
        acc = D[:, 0]
        for j in range(1, e - a):
            acc = lconv(acc, D[:, j])
        P = acc.exp()
        T = self.T[:, blk].long().clamp(max=P.shape[1] - 1)
        cdf = torch.cumsum(P, 1)
        below = torch.where(T > 0, cdf.gather(1, (T - 1).clamp(min=0)[:, None]).squeeze(1), torch.zeros_like(T, dtype=P.dtype))
        self.Tq.append((below + .5 * P.gather(1, T[:, None]).squeeze(1)).cpu().numpy())

    @torch.no_grad()
    def skeleton(self, start_s=0):
        for j in range(self.n6):
            blk = int(BLK6[j])
            self.cur_blk = blk
            if j == BSEG[blk]:
                self.block_quantile(blk)
                if 'top' in self.wl:
                    self.look.begin('top', blk, self.T)
            self.top_unit4(j)
            for typ, ids in (('K1', [j]), ('K2a', [2 * j, 2 * j + 1]), ('K2b', [2 * j, 2 * j + 1])):
                for i in ids:
                    self.k_split(typ, i)
        self.set_run()
        for s in (3, 4, 5):
            kp = SPL[s][1]
            for i in range(n_of(kp, self.H)):
                j6 = i * kp // 144
                blk = int(BLK6[min(j6, 60)])
                self.cur_blk = blk
                if i == block_range(kp, blk)[0]:
                    self.lex.zero_()
                    if f'W{s}' in self.wl:
                        self.look.begin(f'W{s}', blk, self.T)
                self.cur = (j6, i if s == 5 else None)
                self.w_split4(s, i)
                self.k_split(f'K{s}', i)

    @torch.no_grad()
    def a6(self):
        for i in range(n_of(6, self.H)):
            self.cur = (i * 6 // 144, None)
            _, v = self.low_draw('A6', i)
            self.ts.A6[:, i] = v

    def k_split(self, typ, i):
        s, _ = SPLIT3[typ]
        kp = SPL[s][1]
        self.cur = (min(i * kp // 144 if kp != 48 else (72 * i + 24) // 144, 60), self.cur[1])
        return super().k_split(typ, i)

    def report(self):
        n3 = self.ts.hk[3].shape[1]
        S3 = (self.sc.s_t(self.ts.hk[3][..., 0], self.ctx3[:, :n3]) * self.cal3[:, :n3]).float()
        n3 = S3.shape[1]
        cs = torch.cat([torch.zeros(self.B, 1, device=self.dev), S3.cumsum(1)], 1)
        e = torch.tensor(BSEG * 48, device=self.dev).clamp(max=n3)
        Sb = cs[:, e[1:]] - cs[:, e[:-1]]
        lvls = {k: dict(v, kl_mean=v['kl'] / max(v['n'], 1)) for k, v in self.wst.items()}
        return dict(Sb=Sb.cpu().numpy(), T=self.T.cpu().numpy(), dead_blk=self.dead_blk.cpu().numpy(), levels=lvls, ess=np.array(self.ess), Tq=np.stack(self.Tq, 1),
                    cfg_kl={k: v[0] / max(v[1], 1) for k, v in self.dist_kl.items()}, stats=dict(self.stats))
