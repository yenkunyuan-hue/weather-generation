"""B8 generation pieces.

RetryMix (section 6): after the skeleton, every row (synthetic year) that met a dead end is thrown away and generated again
with a new random seed (same class, same configuration, same given quantities and targets), up to 20 times. Only dead ends
trigger this. Before-retry counts are kept: dead0 (dead ends per row in the first attempt), tries (re-generations per row).
LMix (sections 3-4): the long-lull weight from q_L (b8_q) on the candidates of every level: S1 (window around T_b) and / or S2
(tilt on (L48_b, 1{L48_b > 0})). Weights multiply with G-tilt and the calm lookahead P; pruning stays on the calm P only.

python -m b1.b8_gen gp3 PART [NPART=4]   GP3: P3 setting, train calendar years (cycled), T2 from the leave-one-year-out
                                         regression; 200 years in NPART parts -> b1/out/b8_gp3_{PART}.npz
"""
import math
import os
import sys
import time

import numpy as np
import torch

import b1.b6_gen as G6
from b1.b4_gen import BLK6, LookMLP
from b1.b4core import NBLK
from b1.prep import OUT

dev = G6.dev
MAXTRY = 20


class RetryMix:
    """mixin before a Gen6 subclass; needs self._ctor = (args, kwargs) and self._post(sub) to rebuild the setup."""

    def skeleton(self, *a, **k):
        super().skeleton(*a, **k)
        if getattr(self, '_is_sub', False):
            return
        self.dead0 = self.dead_blk.sum(1).clone()
        self.tries = torch.zeros(self.B, dtype=torch.long, device=self.dev)
        rows = torch.nonzero(self.dead0 > 0).squeeze(1)
        att = 0
        while len(rows) and att < MAXTRY:
            att += 1
            sub = self.spawn(rows, att)
            sub.skeleton()
            self.merge(sub, rows)
            self.tries[rows] += 1
            rows = rows[sub.dead_blk.sum(1) > 0]
        self.retry_left = int(len(rows))

    def spawn(self, rows, att):
        args, kw = self._ctor
        args = list(args)
        r = rows.cpu().numpy()
        args[7] = [self.rep[i] for i in r]           # seqs (one per row)
        args[8] = 1                                  # nsamp
        args[10] = int(self._seed0) + 104729 * att + 7 * int(r[0])
        args[12] = self.T[rows].cpu()                # targets
        sub = type(self)(*args, **kw)
        sub._is_sub = True
        sub._prow, sub._parent = r, self
        self._post(sub)
        return sub

    def merge(self, sub, rows):
        ts, tz = self.ts, sub.ts

        def put(dst, src):                            # per-row tensors; the sub batch may be shorter in time
            n = min(dst.shape[1], src.shape[1]) if dst.dim() > 1 else None
            if n is None:
                dst[rows] = src
            else:
                dst[rows, :n] = src[:, :n]

        for K in ts.hk:
            put(ts.hk[K], tz.hk[K])
        for nm in ('tau', 'sig', 'run'):
            put(getattr(ts, nm), getattr(tz, nm))
        for K in ts.cn:
            put(ts.cn[K], tz.cn[K])
        for s in (3, 4, 5):
            put(self.ztok[s], sub.ztok[s])
            put(self.zfine[s], sub.zfine[s])
        put(self.dead_blk, sub.dead_blk)
        if hasattr(self, 'dead_seg'):
            put(self.dead_seg, sub.dead_seg)
        if self.Tq and sub.Tq:
            r = rows.cpu().numpy()
            for b in range(min(len(self.Tq), len(sub.Tq))):
                self.Tq[b][r] = sub.Tq[b]
        put(self.cum5, sub.cum5)
        for k, v in sub.wst.items():                  # level stats: add the re-generated rows' counts
            st = self.wst.setdefault(k, dict(n=0, dead=0, jfail=0, excl=0., excl_mass=0., kl=0.))
            for kk in st:
                st[kk] += v.get(kk, 0)
        for nm in getattr(self, 'merge_extra', ()):
            put(getattr(self, nm), getattr(sub, nm))


class LMix:
    """mixin before a Gen6 subclass: long-lull weight from q_L on every level's candidates.
    set_l(ql, mode, occ=None, theta=None, b=0., size=None):
      S1  occ = (p, g) (B, 12): weight q_L(>0) * clip(p / g) + q_L(0) * clip((1 - p) / (1 - g))     (b8_occ)
      S2  theta, b: sum_l q_L(l) exp(theta . (L48(l), 1{L48(l) > 0}) + b)                           (b8_theta, unchanged)
      S12 S1 x exp(theta_s * L48(l) + b_s) on the classes L48 > 0 only; size = (theta_s, b_s)        (b8_occ)
    every factor clipped to [1/20, 20]."""

    def set_l(self, ql, mode, occ=None, theta=None, b=0., size=None, open_mean=140.):
        from b1.b8_q import HI, LO
        self.ql, self.lmode = ql, mode
        cl = math.log(20)
        lo, hi = torch.tensor(LO, dtype=torch.float64, device=self.dev), torch.tensor(HI, dtype=torch.float64, device=self.dev)
        rep = (lo + hi) / 2
        rep[0], rep[-1] = 0., open_mean
        self.lw_tab = torch.zeros(self.B, NBLK, len(LO), dtype=torch.float64, device=self.dev)   # log weight per (row, block, class)
        if mode in ('S1', 'S12'):
            p, g = (torch.as_tensor(x, dtype=torch.float64, device=self.dev) for x in occ)
            self.lw_tab[..., 0] += torch.log((1 - p) / (1 - g)).clamp(-cl, cl)
            self.lw_tab[..., 1:] += torch.log(p / g).clamp(-cl, cl)[..., None]
        if mode == 'S2':
            ph = torch.stack([rep, (rep > 0).double()], -1)
            self.lw_tab += (ph @ torch.tensor(theta, dtype=torch.float64, device=self.dev) + b).clamp(-cl, cl)[None, None]
        if mode == 'S12':
            th_s, b_s = size
            self.lw_tab[..., 1:] += (th_s * rep[1:] + b_s).clamp(-cl, cl)[None, None]
        self.s1 = False
        self.llog = {'top': [], 3: [], 4: [], 5: []}
        self._lsplit = None
        return self

    def _ustate(self):
        n3 = self.ts.hk[3].shape[1]
        from b1.b8_q import up
        return torch.stack([up(self.ts.hk[K][..., 0].float(), K, n3) for K in (144, 24, 12, 6, 3)], 1)

    def lweight(self, layer, i, cand):
        """cand (B, C, m) child values per 3 h of parent i -> log weight (B, C)."""
        from b1.b8_q import LAYERS, state_feat
        B, C = cand.shape[:2]
        Kp = LAYERS[layer][1]
        blk = int(BLK6[min(i * Kp // 144, 60)])
        nd3 = torch.tensor([q['ndays'] * 8 for q in self.rep], device=self.dev)
        t = lambda v: torch.full((B,), v, dtype=torch.long, device=self.dev)
        X = state_feat(self._ustate(), nd3, t(layer), t(i), t(blk), cand)
        lp = self.ql.dist(X).view(B, C, -1).double()
        tab = self.lw_tab[:, blk][:, None]
        lw = torch.logsumexp(lp + tab, -1)
        if self.s1:
            lw = lw.clamp_min(self.lfloor)
        key = 'top' if layer == 0 else layer + 2
        if len(self.llog[key]) < 400:
            self.llog[key].append(lw.float().cpu())
        return lw

    def top_logw(self, j, days):
        lw = super().top_logw(j, days)
        l = self.lweight(0, j, days.repeat_interleave(8, -1))
        return l if lw is None else lw + l

    def w_split4(self, s, i):
        self._lsplit = (s, i)
        try:
            return super().w_split4(s, i)
        finally:
            self._lsplit = None

    def low_logw(self, s, a, b, left, rightP, ka):
        lw = super().low_logw(s, a, b, left, rightP, ka)
        if self._lsplit is None:
            return lw
        _, i = self._lsplit
        m = ka // 3
        B = a.shape[0]
        if s == 5:                                             # 32 coarse classes (median fine), broadcast to the 32 x 32 grid
            from b1.b3core import NB
            ac, bc = a.view(B, -1, NB)[:, :, NB // 2], b.view(B, -1, NB)[:, :, NB // 2]
        else:
            ac, bc = a, b
        cand = torch.cat([ac[..., None].expand(-1, -1, m), bc[..., None].expand(-1, -1, m)], -1)
        l = self.lweight(s - 2, i, cand)
        if s == 5:
            l = l[:, :, None].expand(-1, -1, a.shape[1] // l.shape[1]).reshape(B, -1)
        return l if lw is None else lw + l


def make_l(base):
    class GenL(LMix, base):
        pass

    GenL.__name__ = f'L_{base.__name__}'
    return GenL


def l_post(base_post, ql, mode, occ=None, theta=None, b=0., size=None, open_mean=140.):
    """post(G): P3 setup + the long-lull config; a re-generation sub batch takes its rows of occ = (p, g)."""

    def post(G):
        base_post(G)
        o = occ
        if o is not None and getattr(G, '_prow', None) is not None:
            r = torch.as_tensor(G._prow)
            o = tuple(torch.as_tensor(x)[r] for x in occ)
        G.set_l(ql, mode, o, theta, b, size, open_mean)
    return post


def make_retry(base, post):
    """class (RetryMix + base); instances remember their constructor args; post(G) rebuilds the setup (look, tau, eps, ...)."""

    class GenR(RetryMix, base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self._ctor, self._seed0, self._post = (a, k), a[10], post

    GenR.__name__ = f'R_{base.__name__}'
    return GenR


def p3_post(qn, tau, eps):
    from b1.b6p import setup

    def post(G):
        G.look = LookMLP(G, qn)
        setup(G, qn, tau=tau, eps=eps, carry=True)
    return post


def gp3(part, npart=4, ny=200, lcfg=None, tag=None, seed0=5000):
    """train calendar years with the P3 setting (+ lcfg = (mode, theta, b) long-lull weights when given)."""
    from b1.b6core import load_m
    from b1.b6p import eps_units, train_T2
    t0 = time.time()
    D, sst = G6.load_all()
    M = load_m(dev)
    T2 = train_T2(D)
    yrs = D['yr_tr']
    idx_all = [k % len(yrs) for k in range(ny)]
    per = ny // npart
    idx = idx_all[part * per:(part + 1) * per]
    top, (nets, _) = G6.load_top(), G6.load_low()
    sel, hist = G6.load_sel_hist()
    wt, wl = G6.weights_of('tilt')
    qn = G6.load_q6('G1tilt')
    tau, eps = 0.1, eps_units()
    if lcfg is None:
        cls = make_retry(G6.Gen6, p3_post(qn, tau, eps))
    else:
        from b1.b8_q import load_ql
        ql, ck = load_ql()
        mode, th, b = lcfg
        cls = make_retry(make_l(G6.Gen6), l_post(p3_post(qn, tau, eps), ql, mode, None, th, b, None, ck['open_mean']))
    out = {f'V{K}': [] for K in (144, 24, 12, 6, 3)}
    dead0, tries = [], []
    for a in range(0, len(idx), 25):
        ii = idx[a:a + 25]
        seqs = [yrs[k] for k in ii]
        T = torch.tensor(T2[ii], dtype=torch.float32)
        G = cls(top, nets, sel, hist, D['bins6'], D['a6'], D['st'], seqs, 1, dev, seed0 + 1000 * part + a, D['sc_formal'], T, qn, M, sst,
                wl=('W5', 'W4', 'W3', 'top'), wtop=wt, wlow=wl)
        G._post(G)
        G.skeleton()
        for K in (144, 24, 12, 6, 3):
            out[f'V{K}'].append(G.ts.hk[K][..., 0].cpu().numpy())
        dead0.append(G.dead0.cpu().numpy()), tries.append(G.tries.cpu().numpy())
        print('gp3 part', part, a + len(ii), '/', len(idx), f'{time.time() - t0:.0f}s', 'dead0', int(G.dead0.sum()), 'tries', int(G.tries.sum()),
              'left', G.retry_left, flush=True)
    Z = {k: np.concatenate(v) for k, v in out.items()}
    Z.update(year_idx=np.array(idx), dead0=np.concatenate(dead0), tries=np.concatenate(tries), T2=T2[idx])
    np.savez(f'{OUT}/{tag or "b8_gp3"}_{part}.npz', **Z)
    print('done', f'{time.time() - t0:.0f}s', flush=True)
    return Z


def s2check(n=40):
    """section 4: 40 train-year synthetic years with S2 on; block phi means (generated, real train); if a component is off by
    more than 2 standard errors of the real block mean, solve theta once more on these samples (theta += delta) -> b8_theta.json."""
    import json
    from b1.b4_prep import load
    from b1.b8_l48 import block_L
    from b1.b8_q import fit_theta, phi2
    R = json.load(open(f'{OUT}/b8_theta.json'))
    t0 = time.time()
    Z = gp3(0, 1, n, ('S2', R['theta'], R['b']), 'b8_s2check', seed0=9000)
    Dl = load()
    yrs = Dl['yr_tr']
    Lg = np.stack([block_L(Z['V3'][k], yrs[i]['ndays']) for k, i in enumerate(Z['year_idx'])]).ravel()
    Lr = np.concatenate([block_L(q['h'][3]['V'], q['ndays']) for q in yrs])
    Lrh = np.concatenate([block_L(q['h'][3]['V'], q['ndays']) for q in Dl['yr_ho']])
    Pr, Pg = phi2(Lr), phi2(Lg)
    se = Pr.std(0) / np.sqrt(len(Pr))
    gap = Pg.mean(0) - Pr.mean(0)
    off = bool((np.abs(gap) > 2 * se).any())
    chk = dict(n_years=n, phi_gen_S2=Pg.mean(0).tolist(), phi_real_train=Pr.mean(0).tolist(), gap=gap.tolist(), se_real=se.tolist(), off=off,
               dead0=int(Z['dead0'].sum()), tries=int(Z['tries'].sum()), time=time.time() - t0)
    if off and R.get('round', 1) == 1:
        k = int(round(len(Lg) * .9))
        d = fit_theta(Lr, Lg[:k], Lrh, Lg[k:])
        R['round1'] = dict(theta=R['theta'], b=R['b'], lam=R['lam'], J_holdout=R['J_holdout'])
        R['delta'] = d
        R['theta'] = (np.array(R['theta']) + np.array(d['theta'])).tolist()
        R['b'] = R['b'] + d['b']
        R['round'] = 2
    R['s2check'] = chk
    json.dump(R, open(f'{OUT}/b8_theta.json', 'w'), indent=1)
    print(json.dumps(chk), 'round', R['round'], 'theta', R['theta'], flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'gp3':
        gp3(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    elif sys.argv[1] == 's2check':
        s2check()
