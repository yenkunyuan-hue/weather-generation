"""B15 supplement: calm only as a soft condition of the upper levels, the lower chain never sees it; whole chain checked per month
block at the hourly level, failed blocks re-run from TopM down. Sampling only, all checkpoints are B15's, lower chain K.

Columns, BASE = A | K (checkpoints of TopM / TopJ):
  s0-BASE, s0-off-BASE, s0-g-BASE      whole-year pass, B15's M column code; C_b given / not given / given with guidance w = 1
  s0b-BASE                             the block-by-block generator below without any check (effect of the block lookahead alone)
  sA2 | sB6 | sB12 | sB24 [-g] -BASE   block by block with re-runs
Block-by-block generator. Block b = segments [a, e), D = 6 e its last day + 1. One attempt:
  TopM  blocks b, b+1, b+2 (the last two provisional)        TopJ  segments a .. e+1 (two provisional)
  solar K1 / K2 same segments                                states to day D+8    W3 to D+6, W4 to D+5, W5 and A6 to D+4
  DF3   hours from segment a-1 to day D+4; accepted hours are held at their accepted values in every denoising step (x_T kept too);
        24-d knob of DF3 from the 3 h values known at that time (accepted + this attempt)
  kept: [a, e). Attempt 1 of block b + 1 goes on from the provisional part that the kept end of block b was drawn against (so without
  re-runs the law is that of a whole-year pass, no extra jump at the edge); attempts 2.. throw it away and draw block b + 1 from TopM down.
  Everything before a is never changed.
Every network sees complete neighbours (no window of a kept split reaches past the provisional part).
Attempts are drawn in parallel and the one with the smallest number that passes is taken (same law as one after the other), at most
50 per block; then the attempt with the smallest max(|block error| / block tolerance, |cumulative error| / yearly tolerance) stays.

python -m b1.b15s_gen run COL SEED GROUP[,GROUP..]     GROUP hold | eval | train (x 8) | q16 | q4 (2019, 2020) | yYYYY (x 200)
"""
import os

os.environ.setdefault('B9_MAXTRY', '0')
os.environ.setdefault('B9_EXACT', '2')

import json            # noqa: E402
import math            # noqa: E402
import sys             # noqa: E402
import time            # noqa: E402
from types import SimpleNamespace   # noqa: E402

import numpy as np     # noqa: E402
import torch           # noqa: E402

import b1.b15_gen as GEN                          # noqa: E402
import b1.b15_state as ST                         # noqa: E402
from b1.b10_gen import feas_k_t                   # noqa: E402
from b1.b15core import (BSEG, JT, MI, MTYPES, N6, NBLK, block_q, build_J, build_M, load_net, mdecode, mpartial, mtypes,   # noqa: E402
                        shape_decode, slim, solve_log)
from b1.b4core import SU                          # noqa: E402
from b1.b9_low import set_c3                      # noqa: E402
from b1.core import CALM, KINDS, SPL, n_of        # noqa: E402
from b1.prep import OUT                           # noqa: E402

G13, dev = GEN.G13, GEN.dev
SMOKE = bool(os.environ.get('B15S_SMOKE'))
SDIR = f'{OUT}/b15s' + ('/smk' if SMOKE else '')
GDIR = f'{SDIR}/gen'
SLOTS, KMAX, TRYMAX, DFB = int(os.environ.get('B15S_SLOTS', 512)), 16, 50, int(os.environ.get('B15S_DFB', 64))
H = N6 * 144


# ------------------------------------------------------------------ columns
def scol(col):
    """-> base, rule (None whole-year | 'b' no check | (kind, pct)), calm condition on, guidance"""
    p = col.split('-')
    base, on, g = p[-1], 'off' not in p, 1. if 'g' in p else 0.
    r = {'s0': None, 's0b': 'b', 'sA2': ('A', .02), 'sB6': ('B', .06), 'sB12': ('B', .12), 'sB24': ('B', .24)}[p[0]]
    return base, r, on, g

PIN = os.environ.get('B15S_PIN', '1') == '1'          # 0: accepted hours only re-drawn from their x_T (jumps at block edges)


def groups(g):
    if g in ('q16', 'q4'):
        return [2019, 2020], int(g[1:])
    return _gy(g)


_gy = GEN.group_years


class CFG:
    """classifier-free guidance on C_b: logits cond + w (cond - uncond), coarse and fine head. Uncond = the dropped condition of training."""

    def __init__(self, net, w):
        self.n, self.w, self.M = net, w, net.kind == 'M'

    def trunk(self, x, mk, cd, t):
        u = x.clone()
        if self.M:
            u[:, 0, 49:51] = 0.
            u[:, 1:13, 2:4] = 0.
        else:
            u[:, 11, 0:2] = 0.
            u[:, 0, 7:9] = 0.
        return self.n.trunk(x, mk, cd, t), self.n.trunk(u, mk, cd, t)

    def _m(self, a, b):
        a, b = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
        return a + self.w * (a - b)

    def head_c(self, h):
        return self._m(self.n.head_c(h[0]), self.n.head_c(h[1]))

    def fine(self, h, c):
        return self._m(self.n.fine(h[0], c), self.n.fine(h[1], c))


def wnet(net, g):
    return CFG(net, g) if g else net


# ------------------------------------------------------------------ whole-year columns through B15's own code
def run_year(col, seed, group):
    base, _, on, g = scol(col)
    sM, sJ, cf = GEN.sample_M, GEN.sample_J, GEN.cfg
    try:
        GEN.GDIR, GEN.group_years = GDIR, groups
        GEN.cfg = lambda c: cf(f'M-{base}')
        GEN.sample_M = lambda net, S, calm, gen: sM(wnet(net, g), S, on, gen)
        GEN.sample_J = lambda net, st, six, S, calm, gen, W=None: sJ(wnet(net, g), st, six, S, on, gen, W)
        GEN.run('FULL', col, seed, group)
    finally:
        GEN.sample_M, GEN.sample_J, GEN.cfg = sM, sJ, cf


# ------------------------------------------------------------------ block by block
def rows_of(d, n):
    """names of the per-row tensors of an object's __dict__ (first dimension n)."""
    return [k for k, v in d.items() if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == n]


class Blocks:
    NY = 37                                        # rows of the template generator (a size no other tensor has)

    def __init__(self, col, seed, years, nsamp, gseed):
        self.base, self.rule, self.on, g = scol(col)
        self.M = G13.Mods('K_K_s%d' % seed)
        self.st = G13.data()['D']['st']
        Y_ = GEN.all_years()
        ys = list(dict.fromkeys(years))
        real = [Y_[y] for y in ys]
        S = [slim(q) for q in real]
        z = np.full(N6, 5.)
        tpl = [GEN.clean_q(real[k % len(ys)], z, z / 5, z / 10, z / 100) for k in range(self.NY)]
        G = G13.make_gen(self.M, tpl, 1, gseed, np.zeros((self.NY, NBLK)), False, wl_levels=('W5', 'W4', 'W3'))
        G.ts.noknob = True
        G._post(G)
        assert int(G.H) == H, G.H
        self.G, self.NYs = G, len(ys)
        self.tsn = [k for k in rows_of(G.ts.__dict__, self.NY) if k != 'qtab']
        self.gn = rows_of(G.__dict__, self.NY)
        self.ts0 = {k: getattr(G.ts, k) for k in self.tsn}
        self.hk0 = dict(G.ts.hk)
        self.g0 = {k: getattr(G, k) for k in self.gn}
        self.gd0 = {k: {a: v for a, v in d.items()} for k, d in G.__dict__.items()
                    if isinstance(d, dict) and d and all(torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == self.NY for v in d.values())}
        self.cn0 = dict(G.ts.cn)
        self.gen = torch.Generator(device=dev).manual_seed(gseed + 31)
        G.gen = self.gen
        # rows
        self.yi = torch.tensor([ys.index(y) for y in years for _ in range(nsamp)], device=dev)
        self.N = N = len(self.yi)
        memo = [S[int(k)] for k in self.yi.cpu()]
        f, w, gs, gK = GEN.month_given(memo)
        ff = f.float()
        if not self.on:
            ff[..., 2] = 0.
        self.F = dict(f=f, ff=ff, g=gs, gK=gK)
        self.W = w
        t = lambda a, ty=torch.float32: torch.tensor(np.stack(a), dtype=ty, device=dev)
        self.cs = t([q['cs'][:H] for q in real])
        self.doy6 = t([s['doy'] for s in S])
        self.dday = t([q['doya'][np.minimum(np.arange(366) * 24 + 12, len(q['doya']) - 1)] for q in real], torch.float64)
        self.med = torch.tensor(np.stack([self.st.med24[q['doyi'][::24][:366]] for q in real]), dtype=torch.float32, device=dev)
        self.ndy = torch.tensor([q['ndays'] for q in real], device=dev)
        self.Csrc = torch.tensor(np.stack([ST.calm_blocks(q) for q in real]) // SU, dtype=torch.float64, device=dev)          # hours
        self.mnet, self.jnet = (wnet(load_net(f'{GEN.MDIR}/{k}_{self.base}_s{seed}.pt', dev), g) for k in 'MJ')
        self.mid = GEN.bins_mid()
        nb = ST.load_nb(seed)
        self.nb = nb
        self.pv, self.pc = nb.pv.to(dev).float(), nb.pc.to(dev).float()
        self.nbmu, self.nbsd = (torch.tensor(np.asarray(x), dtype=torch.float64, device=dev) for x in (nb.mu, nb.sd))
        # accepted state per row
        yi = self.yi
        self.A = dict(six=torch.zeros(N, N6, 4, dtype=torch.float64, device=dev), days=torch.zeros(N, N6, 6, dtype=torch.float64, device=dev),
                      c3=torch.zeros(N, H // 3, device=dev), A6=torch.zeros(N, H // 6, device=dev), x=torch.zeros(N, 2, H, device=dev), x0=torch.zeros(N, 2, H, device=dev),
                      v=torch.zeros(N, H, device=dev), ghi=torch.zeros(N, H, device=dev))
        for K in KINDS:
            if K > 2:
                z = self.hk0[K][yi].clone()
                z[..., [0, 1, 3, 4]] = 0.
                self.A[f'hk{K}'] = z
        self.U = {k: n for k, n in (('six', 144), ('days', 144), ('c3', 3), ('A6', 6), ('x', 1), ('x0', 1), ('v', 1), ('ghi', 1))}    # hours per step
        self.U.update({f'hk{K}': 72 if K == 48 else K for K in KINDS if K > 2})
        self.dead = torch.zeros(N, 3, device=dev)
        self.prov = None                               # dead ends in the provisional part
        self.Cgen = torch.zeros(N, NBLK, dtype=torch.float64, device=dev)
        self.log = dict(tries=np.zeros((N, NBLK), int), ok=np.zeros((N, NBLK), bool), first=np.zeros((N, NBLK)), first_ok=np.zeros((N, NBLK), bool),
                        fail_block=np.zeros((N, NBLK), int), fail_cum=np.zeros((N, NBLK), int), fail_both=np.zeros((N, NBLK), int),
                        dead=np.zeros((N, NBLK, 3)), dead_all=np.zeros((N, NBLK, 3)))          # dead ends W3 / W4 / W5: kept attempt; sum over all used attempts
        self.sec = dict(top=0., state=0., low=0., df=0.)
        self.natt = 0

    # -------------------------------------------------------- one attempt of block b for a list of rows
    def setup(self, r):
        """slot generator for rows r (repeats allowed)."""
        G, ts = self.G, self.G.ts
        y = self.yi[r]
        for k in self.tsn:
            setattr(ts, k, self.ts0[k][y])
        for k, v in self.cn0.items():
            ts.cn[k] = v[y]
        for k in self.gn:
            setattr(G, k, self.g0[k][y].clone())
        for k, d in self.gd0.items():
            getattr(G, k).update({a: v[y].clone() for a, v in d.items()})
        G.B = ts.B = len(r)
        G.bb = torch.arange(len(r), device=dev)
        G._prev, G._in2 = None, None
        for k in (3, 4, 5):
            G.dlog[k].clear(), G.alog[k].clear()
        for k in ('wlog',):
            for x in getattr(G, k).values():
                x.clear()
        G.ess, G.M_b = [], np.zeros((len(r), NBLK), int)
        return G, ts, y

    def top(self, b, r, six, days, cont):
        B = len(r)
        e0 = int(BSEG[min(b + 3, NBLK)])
        F = {k: v[r] for k, v in self.F.items()}
        keep = torch.full((B,), float(self.on), device=dev)
        fail = 0
        for i in range(b + 2 * cont, min(b + 3, NBLK)):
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
            fail += int((vals[4] > 0).sum()) if i == b + 2 * cont else 0
            six[:, a:a + n] = torch.stack(vals[:4], -1)
        # TopJ inputs
        m6, s6, k6, sk6 = six.unbind(-1)
        d = lambda x: x.float()
        dd = torch.zeros_like(m6)
        dd[:, 1:e0 - 1] = m6[:, 2:e0] - m6[:, :e0 - 2]
        gs = torch.where(dd != 0, torch.sign(dd), torch.ones_like(dd)).float()
        st = self.st
        X = dict(m6=d(m6), s6=d(s6), k6=d(k6), zs6=d((s6 - st.g_mu[0]) / st.g_sd[0]), zsk6=d((sk6 - st.g_mu[1]) / st.g_sd[1]), g=gs,
                 doy=self.doy6[self.yi[r]], days=days.float())
        bb = torch.arange(B, device=dev)
        n6 = torch.full((B,), N6, device=dev)
        Cf = F['f'][..., 2].float() * float(self.on)
        for j in range(int(BSEG[b]) + 2 * cont, min(int(BSEG[b + 1]) + 2, N6)):
            blk = int(np.searchsorted(BSEG, j, side='right') - 1)
            L = int(BSEG[blk + 1] - BSEG[blk])
            pos = torch.tensor([[(j - BSEG[blk]) / 5, float(L == 6)]], dtype=torch.float32, device=dev).expand(B, 2)
            jj = torch.full((B,), j, device=dev)
            tau = torch.zeros(B, 4, dtype=torch.float64, device=dev)
            for k, t in enumerate(JT):
                x, mk, cd = build_J(X, bb, jj, n6, tau, k, Cf[:, blk], keep, pos)
                hq = self.jnet.trunk(x, mk, cd, torch.full((B,), k, device=dev))
                c, fi = GEN.draw(self.jnet, hq, self.gen, t == 'S5')
                if fi is None:
                    sg = 2. * c - 1
                else:
                    tau[:, k] = self.mid['J'][t][c, fi]
            dy, fl, _ = solve_log(shape_decode(tau, sg, gs[:, j]), m6[:, j], s6[:, j])
            fail += int(fl.sum()) if j < BSEG[b + 1] else 0
            days[:, j] = dy
            X['days'][:, j] = dy.float()
        return gs, X, fail

    def states(self, r, d0, d1, dm, six, cp):
        """free K+nb states of days [d0, d1) given the daily means dm (B, 366) known to day d1 + 2; cp (B,) last state before d0."""
        y = self.yi[r]
        B, nd = len(r), self.ndy[y]
        k = self.nb.k
        D = torch.arange(d0, d1, device=dev)
        nn = D[:, None] + torch.arange(-k, k + 1, device=dev)
        ok = (nn >= 0)[None] & (nn[None] < nd[:, None, None])
        ld = torch.log(dm.double().clamp_min(.1) / CALM)
        X = torch.where(ok, ld[:, nn.clamp(0, 365)], torch.zeros((), dtype=torch.float64, device=dev))
        j6 = D // 6
        X = torch.cat([X, six[:, j6, 0][..., None], six[:, j6, 1][..., None]], -1)
        mi = (~ok)[..., [j for j in range(2 * k + 1) if j != k]].double()
        an = self.dday[y][:, D]
        base = torch.cat([(X - self.nbmu) / self.nbsd, mi, torch.sin(an)[..., None], torch.cos(an)[..., None]], -1)       # (B, nd, p)
        T, p = len(D), base.shape[-1]
        LP = []
        feas = feas_k_t(dm[:, D].double(), self.nb.DM)
        for c in (0., 1.):
            z = self.pc(torch.cat([base, torch.full((B, T, 1), c, device=dev, dtype=torch.float64)], -1).float())
            LP.append(torch.softmax(z.masked_fill(~feas, -1e9).double(), -1))
        LP = torch.stack(LP, 2)                                                         # (B, T, 2, 9)
        E8 = torch.eye(8, device=dev, dtype=torch.float64)
        P1 = []
        for c in (0., 1.):
            z = torch.cat([base[:, :, None].expand(B, T, 8, p), E8[None, None].expand(B, T, 8, 8), torch.full((B, T, 8, 1), c, device=dev, dtype=torch.float64)], -1)
            P1.append(torch.sigmoid(self.pv(z.float())).squeeze(-1).double())
        P1 = torch.stack(P1, -1)                                                        # (B, T, 8, 2)
        out = torch.zeros(B, T, 8, dtype=torch.long, device=dev)
        bb = torch.arange(B, device=dev)
        rnd = torch.rand(B, T, 8, generator=self.gen, device=dev, dtype=torch.float64)
        c = cp.long()
        for t in range(T):
            n = torch.multinomial(LP[bb, t, c], 1, generator=self.gen).squeeze(1)
            p1 = P1[:, t]
            bw = torch.zeros(B, 9, 10, 2, dtype=torch.float64, device=dev)              # [j, lows left + 1, state before j]; index 0 = -1
            bw[:, 8, 1, :] = 1.
            for j in range(7, -1, -1):
                bw[:, j, 1:] = p1[:, j, None] * bw[:, j + 1, :-1, 1:2] + (1 - p1[:, j, None]) * bw[:, j + 1, 1:, 0:1]
            left = n
            for j in range(8):
                p_ = p1[bb, j, c]
                w1, w0 = p_ * bw[bb, j + 1, left, 1], (1 - p_) * bw[bb, j + 1, left + 1, 0]
                x = (rnd[:, t, j] * (w0 + w1) < w1).long()
                out[:, t, j] = x
                c, left = x, left - x
        out = out * (D[None] < nd[:, None])[..., None]
        return out.reshape(B, -1).float()

    @torch.no_grad()
    def attempt(self, b, r, cont=False):
        """cont: go on from the provisional part stored with the kept attempt of block b - 1."""
        B = len(r)
        a, e = int(BSEG[b]), int(BSEG[b + 1])
        D, T0 = 6 * e, time.time()
        A = {}
        for k, t in self.A.items():
            x = t[r].clone()
            i0 = a * 144 // self.U[k]
            if cont:
                pass
            elif k.startswith('hk'):
                x[:, i0:, [0, 1, 3, 4]] = 0.
            elif k == 'x':
                x[:, :, i0:] = torch.randn(B, 2, H - i0, device=dev, generator=self.gen)
            elif k == 'x0':
                x[:, :, i0:] = 0.
            else:
                x[:, i0:] = 0.
            A[k] = x
        G, ts, y = self.setup(r)
        for K in KINDS:
            ts.hk[K] = A[f'hk{K}'] if K > 2 else self.hk0[K][:1]
        if cont:
            G.mdead_row = G.mdead_row + self.prov[r].to(G.mdead_row.dtype)
        prov = torch.zeros(B, 3, device=dev)
        six, days = A['six'], A['days']
        gs, X, fail = self.top(b, r, six, days, cont)
        e2 = min(e + 2, N6)
        day0 = lambda dx: 6 * a + dx * cont                                             # first day still to be drawn at a level with lookahead dx
        # upper tensors
        ts.hk[144][..., 0], ts.hk[144][..., 1] = X['m6'], X['k6'] * ts.hk[144][..., 2]
        ts.m6raw, ts.s6raw, ts.SS, ts.g = X['m6'], X['s6'], 6 * X['s6'] ** 2, gs
        ts.given = torch.stack([X['zs6'], X['zsk6']], -1)
        ts.A6 = A['A6']
        ts.hk[24][:, 6 * a:6 * e2, 0] = days[:, a:e2].reshape(B, -1).float()
        for j in range(a + 2 * cont, e2):
            G.derive_upper(j)
            for typ, ids in (('K1', [j]), ('K2a', [2 * j, 2 * j + 1]), ('K2b', [2 * j, 2 * j + 1])):
                for i in ids:
                    G.k_split(typ, i)
        dm = ts.hk[24][..., 0]
        s = torch.where(dm > self.med[y], 1., -1.)
        run, c = torch.zeros_like(dm), torch.zeros(B, device=dev)
        for j in range(6 * e2):
            c = torch.where((torch.sign(c) == s[:, j]) & (j > 0), c + s[:, j], s[:, j])
            run[:, j] = c
        ts.run = run.clamp(-30, 30) / 10
        self._t('top', T0)
        T0 = time.time()
        d1 = min(D + 9, 366)
        c3 = A['c3']
        d0 = min(day0(9), 366)
        if d0 < d1:
            c3[:, 8 * d0:8 * d1] = self.states(r, d0, d1, dm, six, c3[:, 8 * d0 - 1] if d0 else torch.zeros(B, device=dev))
        set_c3(ts, c3)
        self._t('state', T0)
        T0 = time.time()
        for s_, dx in ((3, 6), (4, 5), (5, 4)):
            kp = SPL[s_][1]
            lim = e * 144 // kp
            for i in range(day0(dx) * 24 // kp, min((D + dx) * 24 // kp, n_of(kp, H))):
                if i == lim:
                    md = G.mdead_row.clone()
                G.cur_blk = int(np.searchsorted(BSEG, min(i * kp // 144, 60), side='right') - 1)
                G.cur = (i * kp // 144, i if s_ == 5 else None)
                G.w_split4(s_, i)
                G.k_split(f'K{s_}', i)
            if e < N6:
                prov += G.mdead_row - md
                G.mdead_row = md
        for i in range(day0(4) * 4, min((D + 4) * 4, H // 6)):
            G.cur = (i * 6 // 144, None)
            _, ts.A6[:, i] = G.low_draw('A6', i)
        self._t('low', T0)
        T0 = time.time()
        self.df(a, e, A, ts, y)
        self._t('df', T0)
        cal = torch.arange(a * 144, e * 144, device=dev)[None] < 24 * self.ndy[y][:, None]
        Cg = ((A['v'][:, a * 144:e * 144] < CALM) & cal).sum(1).double()
        self.natt += B
        A['prov'] = prov
        return A, Cg, G.mdead_row.clone(), fail

    def _t(self, k, t):
        torch.cuda.synchronize()
        self.sec[k] += time.time() - t

    def df(self, a, e, A, ts, y):
        from b1.b2_df import cond2
        st = self.st
        s0, s1 = max(a - 1, 0), min(e + 1, N6)
        know = min((6 * e + 4) * 8, H // 3)                                            # known 3 h steps
        B = len(y)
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
        h0, hw, h1 = s0 * 144, (s1 - s0) * 144, know * 3
        sl = SimpleNamespace(hk={K: ts.hk[K][:, h0 // K:(h0 + hw) // K] for K in (24, 12, 6, 3)}, doya=ts.doya[:, h0:], hoda=ts.hoda[:, h0:],
                             knob=kn[:, s0:], A6=ts.A6[:, h0 // 6:])
        cs = self.cs[y]
        cond = cond2(sl, G13.data()['D']['a6'], cs[:, h0:h0 + hw])[..., :h1 - h0]
        for k in range(0, B, DFB):
            z = slice(k, k + DFB)
            d, dk = sample_x(self.M.df, cond[z], cs[z, h0:h1], self.M.sd, A['x'][z, :, h0:h1], G13.DFSTEPS,
                             A['x0'][z, :, h0:a * 144] if PIN and a else None)
            p, q = a * 144, e * 144
            A['x0'][z, 0, p:q], A['x0'][z, 1, p:q] = d[:, p - h0:q - h0] / self.M.sd[0], dk[:, p - h0:q - h0] / self.M.sd[1]
            X = ts.hk[3][z, p // 3:q // 3]
            k3 = torch.where(X[..., 2] > 0, X[..., 1] / X[..., 2].clamp_min(1e-6), torch.zeros_like(X[..., 1])).repeat_interleave(3, 1)
            A['v'][z, p:q] = X[..., 0].repeat_interleave(3, 1) * (1 + d[:, p - h0:q - h0])
            A['ghi'][z, p:q] = k3 * (1 + dk[:, p - h0:q - h0]) * cs[z, p:q]

    # -------------------------------------------------------- all blocks
    def store(self, rows, slots, A, Cg, dead, b):
        for k, t in self.A.items():
            t[rows] = A[k][slots]
        self.Cgen[rows, b] = Cg[slots]
        self._dead[rows] = dead[slots]
        self._prov[rows] = A['prov'][slots]

    def run(self):
        t0 = time.time()
        Cs = self.Csrc[self.yi]
        tot = Cs.sum(1)
        avg = tot / 12
        self.fails = 0
        for b in range(NBLK):
            pend, tried = torch.arange(self.N, device=dev), 0
            best = torch.full((self.N,), float('inf'), dtype=torch.float64, device=dev)
            self._dead = torch.zeros(self.N, 3, device=dev)
            self._prov = torch.zeros(self.N, 3, device=dev)
            cum0 = (self.Cgen[:, :b] - Cs[:, :b]).sum(1)
            L = self.log
            while len(pend):
                free = self.rule == 'b'
                cont = b > 0 and tried == 0
                k = 1 if free or cont else max(1, min(KMAX, SLOTS // len(pend), TRYMAX - tried))
                left = []
                per = max(1, SLOTS // k)
                for p in range(0, len(pend), per):
                    rr = pend[p:p + per]
                    r = rr.repeat_interleave(k)
                    A, Cg, dead, fl = self.attempt(b, r, cont)
                    self.fails += fl
                    eb = (Cg - Cs[r, b]).abs()
                    ec = (cum0[r] + Cg - Cs[r, b]).abs()
                    if free:
                        tb, tc = torch.full_like(eb, 1e9), torch.full_like(eb, 1e9)
                    elif self.rule[0] == 'A':
                        tb, tc = self.rule[1] * Cs[r, b], torch.full_like(eb, 1e9)
                    else:
                        tb, tc = self.rule[1] * avg[r], .02 * tot[r]
                    fb, fc = eb > tb, ec > tc
                    good = (~fb & ~fc).view(-1, k)
                    crit = torch.maximum(eb / tb.clamp_min(1e-9), ec / tc.clamp_min(1e-9)).view(-1, k)
                    anyg = good.any(1)
                    s = torch.where(anyg, good.float().argmax(1), crit.argmin(1))
                    sl = torch.arange(len(rr), device=dev) * k + s
                    val = crit.gather(1, s[:, None]).squeeze(1)
                    upd = anyg | (val < best[rr])
                    best[rr] = torch.where(upd, val, best[rr])
                    if upd.any():
                        self.store(rr[upd], sl[upd], A, Cg, dead, b)
                    # log
                    used = torch.where(anyg, s + 1, torch.full_like(s, k))
                    n = torch.arange(k, device=dev)[None] < used[:, None]
                    da = (dead.view(-1, k, 3) * n[..., None]).sum(1).cpu().numpy()
                    R = rr.cpu().numpy()
                    if tried == 0:
                        L['first'][R, b] = Cg.view(-1, k)[:, 0].cpu().numpy()
                        L['first_ok'][R, b] = good[:, 0].cpu().numpy()
                    L['tries'][R, b] += used.cpu().numpy()
                    L['dead_all'][R, b] += da
                    L['ok'][R, b] = anyg.cpu().numpy()
                    for nm, m in (('fail_block', fb & ~fc), ('fail_cum', fc & ~fb), ('fail_both', fb & fc)):
                        L[nm][R, b] += (m.view(-1, k) & n).sum(1).cpu().numpy()
                    left.append(rr[~anyg])
                    del A
                tried += k
                pend = torch.cat(left)
                if tried >= TRYMAX:
                    break
            self.dead += self._dead
            self.prov = self._prov
            L['dead'][:, b] = self._dead.cpu().numpy()
            print(f'block {b} {time.time() - t0:.0f}s tries mean {L["tries"][:, b].mean():.2f} max {L["tries"][:, b].max()} first_ok {L["first_ok"][:, b].mean():.3f}',
                  f'not passed {int((~L["ok"][:, b]).sum())}/{self.N} attempts {self.natt}',
                  f'dead/row {L["dead"][:, b].sum(-1).mean():.3f} (all attempts, per attempt {L["dead_all"][:, b].sum() / L["tries"][:, b].sum():.3f})', {k: round(v) for k, v in self.sec.items()}, flush=True)
        return self


@torch.no_grad()
def sample_x(net, cond, cs, sd, x, steps, x0k=None):
    """b1.df.sample with eta = 0 from a given x_T; x0k (B, 2, n): the first n hours are accepted, their x0 is held at every step."""
    from b1.df import abar, project
    B = cond.shape[0]
    ts = torch.linspace(1, 0, steps + 1, device=dev)
    day = (cs > 0).float()
    for n in range(steps):
        t, tn = ts[n], ts[n + 1]
        ab, abn = abar(t.clamp(min=1e-3)), (abar(tn) if tn > 0 else torch.tensor(1.0, device=dev))
        v = net(x, t.expand(B), cond)
        x0 = ab.sqrt() * x - (1 - ab).sqrt() * v
        d, dk = project(x0[:, 0] * sd[0], x0[:, 1] * sd[1] * day, cs)
        x0 = torch.stack([d / sd[0], dk / sd[1]], 1)
        if x0k is not None:
            x0[..., :x0k.shape[-1]] = x0k
        if tn <= 0:
            x = x0
            break
        eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
        x = abn.sqrt() * x0 + (1 - abn).clamp_min(0).sqrt() * eps
    return x[:, 0] * sd[0], x[:, 1] * sd[1] * day


def run_blocks(col, seed, grps):
    """all groups in one batch of rows, one output file per group."""
    path = lambda g: f'{GDIR}/FULL_{col}_s{seed}_{g}'
    grps = [g for g in grps if not os.path.exists(f'{path(g)}.json')]
    if not grps:
        print(col, seed, 'already done', flush=True)
        return
    t0 = time.time()
    os.makedirs(GDIR, exist_ok=True)
    for ns in sorted({groups(g)[1] for g in grps}):
        gg = [g for g in grps if groups(g)[1] == ns]
        ys = [y for g in gg for y in groups(g)[0]]
        torch.manual_seed(7 + 1000 * seed)
        Bk = Blocks(col, seed, ys, ns, 7 + 1000 * seed + (100000 + 1000 * ys[0] if gg[0].startswith('y') else 0)).run()
        A, o = Bk.A, 0
        N_ = lambda x: x.cpu().numpy()
        nd = N_(Bk.ndy[Bk.yi])
        c3 = N_(A['c3'])
        for g in gg:
            yy = groups(g)[0]
            s = slice(o, o + len(yy) * ns)
            o = s.stop
            Z = dict(v=N_(A['v'][s]), V144=N_(A['six'][s, :, 0]).astype(np.float32), V24=N_(A['hk24'][s, :, 0]), V3=N_(A['hk3'][s, :, 0]),
                     S6=N_(A['six'][s, :, 1]).astype(np.float32), K6=N_(A['six'][s, :, 2]).astype(np.float32), SK6=N_(A['six'][s, :, 3]).astype(np.float32),
                     c3=c3[s].astype(np.int8), A6=N_(A['A6'][s]), mdead_row=N_(Bk.dead[s]), Cgen=N_(Bk.Cgen[s]), Csrc=N_(Bk.Csrc[Bk.yi[s]]),
                     M_b=np.stack([[c3[r, ST.B3[b]:min(ST.B3[b + 1], nd[r] * 8)].sum() for b in range(NBLK)] for r in range(s.start, s.stop)]),
                     years=np.array(yy), nsamp=ns, ndays=nd[s][::ns], **{f'L_{k}': v[s] for k, v in Bk.log.items()})
            if not g.startswith('y'):
                Z['ghi'] = N_(A['ghi'][s])
            assert np.isfinite(Z['v']).all()
            np.savez(f'{path(g)}.tmp.npz', **Z)
            os.replace(f'{path(g)}.tmp.npz', f'{path(g)}.npz')
            json.dump(dict(col=col, seed=seed, group=g, years=yy, nsamp=ns, solver_fails=Bk.fails, attempts_batch=Bk.natt, rows_batch=Bk.N, slots=SLOTS,
                           sec=dict(Bk.sec, total=time.time() - t0)), open(f'{path(g)}.json', 'w'), indent=1)
        print(col, seed, gg, 'done', f'{time.time() - t0:.0f}s', 'attempts', Bk.natt, flush=True)


if __name__ == '__main__':
    cmd, col, seed, gr = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(',')
    if scol(col)[1] is None:
        for g_ in gr:
            run_year(col, seed, g_)
    else:
        run_blocks(col, seed, gr)
