"""Synthetic years, month block by month block (12 blocks of five 6-day segments, the last one six).

One attempt of block b draws, level by level, TopM (month -> 6 d), TopJ (6 d -> 1 d), the number of low 3-h blocks of every day, the splits
1 d -> 12 h -> 6 h -> 3 h (skeleton.py), the amplitude A_r and the hourly residual (diffusion around the smooth line).

Continuity. No level ever sees an open end: each one is drawn AHEAD of the next finer one into the following block (TopM two blocks, TopJ two
segments, states 9 days, W3 6, W4 5, W5 and amplitude 4, hourly 0), because each net reads its neighbours on both sides. The next block's
first attempt goes on from that provisional part; nothing is cut or glued at the end of a month.

Safeguard. Calm hours of the month are only a hint to TopM and TopJ, and no net below the daily mean steers towards them, so their total
scatters. It alone is compared with the source month (not the joins, not the shape); outside the tolerance the block is drawn again, together
with the last days of the block before (REDO), so that the join is generated and not patched.
"""
import pickle
import time
from types import SimpleNamespace

import numpy as np
import torch

import b1.b15_state as ST
import b1.b19_dr as DR
from b1.b10_gen import feas_k_t
from b1.b15core import (BSEG, JT, MI, MTYPES, N6, NBLK, ODIR, block_q, build_J, build_M, g6, load_net, mdecode, midpoints, mpartial, mtypes,
                        shape_decode, slim, solve_log)
from b1.b15_train import win_g
from b1.b2_df import cond2
from b1.b4_prep import load
from b1.b4core import SU
from b1.b6core import load_m, prep6, site_stats
from b1.b9_low import set_c3
from b1.core import CALM, KINDS, SPL, n_of
from b1.prep import OUT
from b1.skeleton import Skeleton

dev = 'cuda'
H = N6 * 144
SLOTS, KMAX, TRYMAX, DFB, DFSTEPS = 512, 16, 50, 64, 100     # rows per batch, parallel attempts, attempts per block, diffusion batch and steps
TOL_BLOCK, TOL_CUM = .12, .02                                # of the mean month's calm hours / of the year's
AHEAD = dict(J=2, S=9, W3=6, W4=5, W5=4, A6=4, DF=0)         # provisional part: TopJ segments, the others days
REDO = dict(S=-3, W3=-5, W4=-6, W5=-7, A6=-7, DF=-8)         # a repeated block starts this many days before its first day
ZERO = dict.fromkeys(REDO, 0)
LEVEL = dict(six='M', days='J', c3='S', A6='A6', x='DF', x0='DF', v='DF', ghi='DF', hk144='J', hk72='J', hk48='J', hk24='J', hk12='W3', hk6='W4', hk3='W5')
HOURS = dict(six=144, days=144, c3=3, A6=6, x=1, x0=1, v=1, ghi=1, hk144=144, hk72=72, hk48=72, hk24=24, hk12=12, hk6=6, hk3=3)     # per step


def source_years():
    """-> data dict, {year: sequence} 2005-2025."""
    D = prep6(load(), load_m('cpu'), site_stats())
    Y = dict(zip(D['yr_tr_years'], D['yr_tr']))
    Y.update({2019: D['yr_ho'][0], 2020: D['yr_ho'][1], **D['ev']})
    return D, Y


def draw(net, hq, gen, two=False):
    lc = net.head_c(hq)
    if two:
        lc = lc.masked_fill(torch.arange(lc.shape[-1], device=dev)[None] >= 2, -1e9)
    c = torch.multinomial(torch.softmax(lc, -1), 1, generator=gen).squeeze(1)
    if two:
        return c, None
    return c, torch.multinomial(torch.softmax(net.fine(hq, c), -1), 1, generator=gen).squeeze(1)


def month_given(S):
    """list of slim source years (one per row) -> (B, 12, 7) features, weights; everything TopM reads."""
    for s in {id(s): s for s in S}.values():
        Bs = [block_q(s, np.array([BSEG[i]]), int(BSEG[i + 1] - BSEG[i])) for i in range(NBLK)]
        f = np.stack([[B['mu'][0], B['sig'][0], B['C'][0], B['K'][0], B['sigK'][0], np.sin(B['doy'][0]), np.cos(B['doy'][0])] for B in Bs])
        s['_mg'] = (f, [B['w'][0] for B in Bs], win_g(f[None, :, 0])[0], win_g(f[None, :, 3])[0])
    f = np.stack([s['_mg'][0] for s in S])
    w = [np.stack([s['_mg'][1][i] for s in S]) for i in range(NBLK)]
    t = lambda a: torch.tensor(a, dtype=torch.float64, device=dev)
    return t(f), [t(x) for x in w], t(np.stack([s['_mg'][2] for s in S])), t(np.stack([s['_mg'][3] for s in S]))


def clean_q(q, m6, s6, k6, sk6):
    """sequence dict without any real wind / solar value below 6 d (NaN), 6-d values as given."""
    nan = lambda a: np.full(len(a), np.nan)
    h = {K: dict(V=nan(x['V']), E=nan(x['E']), Ecs=x['Ecs'], dw=nan(x['V']), dk=nan(x['V'])) for K, x in q['h'].items()}
    Z = np.zeros(len(m6))
    h[144] = dict(V=m6, E=k6 * q['h'][144]['Ecs'], Ecs=q['h'][144]['Ecs'], dw=Z, dk=Z)
    return dict(t0=q['t0'], H=q['H'], ndays=q['ndays'], cs=q['cs'], doya=q['doya'], hoda=q['hoda'], doyi=q['doyi'], h=h,
                given=np.stack([s6, sk6], 1), knob=np.zeros_like(q['knob']), b3=dict(g=g6(m6), Ntot=0.))


class Blocks:
    NY = 37                                        # rows of the template skeleton

    def __init__(self, years, nsamp, seed):
        """years: source years; nsamp synthetic years each."""
        D, Y = source_years()
        self.st = D['st']
        ys = list(dict.fromkeys(years))
        real = [Y[y] for y in ys]
        S = [slim(q) for q in real]
        z = np.full(N6, 5.)
        G = self.G = Skeleton([clean_q(real[k % len(ys)], z, z / 5, z / 10, z / 100) for k in range(self.NY)], D, site_stats())
        assert G.H == H
        self.ts0 = {k: v for k, v in G.ts.__dict__.items() if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == self.NY and k != 'qtab'}
        self.hk0, self.cn0, self.in0 = dict(G.ts.hk), dict(G.ts.cn), G.in_year
        self.gen = G.gen = torch.Generator(device=dev).manual_seed(seed + 31)
        self.yi = torch.tensor([ys.index(y) for y in years for _ in range(nsamp)], device=dev)
        self.N = N = len(self.yi)
        f, self.W, gs, gK = month_given([S[int(k)] for k in self.yi.cpu()])
        self.F = dict(f=f, ff=f.float(), g=gs, gK=gK)
        t = lambda a, ty=torch.float32: torch.tensor(np.stack(a), dtype=ty, device=dev)
        self.cs = t([q['cs'][:H] for q in real])
        self.doy6 = t([s['doy'] for s in S])
        self.dday = t([q['doya'][np.minimum(np.arange(366) * 24 + 12, len(q['doya']) - 1)] for q in real], torch.float64)
        self.med = t([self.st.med24[q['doyi'][::24][:366]] for q in real])
        self.ndy = torch.tensor([q['ndays'] for q in real], device=dev)
        self.Cs = t([ST.calm_blocks(q) for q in real], torch.float64)[self.yi] // SU                         # calm hours of the source blocks
        self.mnet, self.jnet = (load_net(f'{ODIR}/m/{k}_A_s0.pt', dev) for k in 'MJ')
        bins = pickle.load(open(f'{ODIR}/bins.pkl', 'rb'))
        self.midM, self.midJ = ({k: midpoints(v, dev) for k, v in bins[m].items()} for m in 'MJ')
        nb = self.nb = ST.load_nb(0)
        self.pv, self.pc = nb.pv.to(dev).float(), nb.pc.to(dev).float()
        self.nbmu, self.nbsd = (torch.tensor(np.asarray(x), dtype=torch.float64, device=dev) for x in (nb.mu, nb.sd))
        self.dr, ck = DR.load_dr(f'{OUT}/b21/ar/AR-D@1000.pt')
        self.sdr = ck['sd']                                                                                 # units of the residual (wind, solar)
        self.sdx = torch.load(f'{OUT}/df_sd.pt', map_location='cpu')['sd']                                # units in which accepted hours are kept
        # accepted values of every row
        Z = lambda *s, dt=torch.float32: torch.zeros(N, *s, dtype=dt, device=dev)
        self.A = dict(six=Z(N6, 4, dt=torch.float64), days=Z(N6, 6, dt=torch.float64), c3=Z(H // 3), A6=Z(H // 6), x=Z(2, H), x0=Z(2, H), v=Z(H), ghi=Z(H))
        for K in KINDS:
            if K > 2:
                x = self.hk0[K][self.yi].clone()
                x[..., [0, 1, 3, 4]] = 0.
                self.A[f'hk{K}'] = x
        self.Cgen = Z(NBLK, dt=torch.float64)
        self.log = dict(tries=np.zeros((N, NBLK), int), ok=np.zeros((N, NBLK), bool), first_ok=np.zeros((N, NBLK), bool))

    def setup(self, r):
        """skeleton object for rows r (repeats allowed)."""
        G, ts, y = self.G, self.G.ts, self.yi[r]
        for k, v in self.ts0.items():
            setattr(ts, k, v[y])
        for k, v in self.cn0.items():
            ts.cn[k] = v[y]
        G.B = ts.B = len(r)
        G.bb = torch.arange(len(r), device=dev)
        G.in_year = self.in0[y]
        return G, ts, y

    def starts(self, b, mode):
        """where each level starts: M block, J segment, the others day. 'cont': behind the provisional part; 'again': a repeated block."""
        a = int(BSEG[b])
        if mode == 'cont':
            p = dict(M=b + 2, J=a + AHEAD['J'], **{k: 6 * a + AHEAD[k] for k in REDO})
        else:
            p = dict(M=b, J=a, **{k: 6 * a + v for k, v in (REDO if b else ZERO).items()})
        p['J'] = min(p['J'], N6)
        for k in REDO:
            p[k] = min(p[k], 366)
        return p

    def top(self, b, r, six, days, p):
        """TopM blocks p[M] .. b+2, TopJ segments p[J] .. e+la-1 in place. -> X (TopJ inputs), solver failures."""
        B, fail = len(r), 0
        e1, jend = min(b + 3, NBLK), min(int(BSEG[b + 1]) + AHEAD['J'], N6)
        F = {k: v[r] for k, v in self.F.items()}
        keep = torch.ones(B, device=dev)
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
                c, fi = draw(self.mnet, hq, self.gen, t.endswith('S'))
                X[:, MI[t]] = c.double() if fi is None else self.midM[(t, n)][c, fi]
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
        Cf = F['f'][..., 2].float()
        for j in range(p['J'], jend):
            blk = int(np.searchsorted(BSEG, j, side='right') - 1)
            L = int(BSEG[blk + 1] - BSEG[blk])
            pos = torch.tensor([[(j - BSEG[blk]) / 5, float(L == 6)]], dtype=torch.float32, device=dev).expand(B, 2)
            jj = torch.full((B,), j, device=dev)
            tau = torch.zeros(B, 4, dtype=torch.float64, device=dev)
            for k, t in enumerate(JT):
                x, mk, cd = build_J(X, bb, jj, n6, tau, k, Cf[:, blk], keep, pos)
                hq = self.jnet.trunk(x, mk, cd, torch.full((B,), k, device=dev))
                c, fi = draw(self.jnet, hq, self.gen, t == 'S5')
                if fi is None:
                    sg = 2. * c - 1
                else:
                    tau[:, k] = self.midJ[t][c, fi]
            dy, fl, _ = solve_log(shape_decode(tau, sg, gs[:, j]), m6[:, j], s6[:, j])
            fail += int(fl.sum())
            days[:, j] = dy
            X['days'][:, j] = dy.float()
        return X, fail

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
    def attempt(self, b, r, mode):
        """-> values of all levels, calm hours of block b and (if its end was redrawn) of block b - 1."""
        B, a, e = len(r), int(BSEG[b]), int(BSEG[b + 1])
        D, p = 6 * e, self.starts(b, mode)
        day = dict(p, M=6 * int(BSEG[min(p['M'], NBLK)]), J=6 * p['J'])
        A = {}
        for k, t in self.base.items():                                  # everything before the start of its level is kept
            x = t[r].clone()
            i0 = day[LEVEL[k]] * 24 // HOURS[k]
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
        X, fail = self.top(b, r, six, days, p)
        self.fails += fail
        G, ts, y = self.setup(r)
        for K in KINDS:
            ts.hk[K] = A[f'hk{K}'] if K > 2 else self.hk0[K][:1]
        jend = min(e + AHEAD['J'], N6)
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
        s = torch.where(dm > self.med[y], 1., -1.)                        # length of the run of windy / calm days
        run, c = torch.zeros_like(dm), torch.zeros(B, device=dev)
        for j in range(6 * jend):
            c = torch.where((torch.sign(c) == s[:, j]) & (j > 0), c + s[:, j], s[:, j])
            run[:, j] = c
        ts.run = run.clamp(-30, 30) / 10
        c3, d0, d1 = A['c3'], p['S'], min(D + AHEAD['S'], 366)
        if d0 < d1:
            c3[:, 8 * d0:8 * d1] = self.states(r, d0, d1, dm, six, c3[:, 8 * d0 - 1] if d0 else torch.zeros(B, device=dev))
        set_c3(ts, c3)
        for s_ in (3, 4, 5):
            kp = SPL[s_][1]
            for i in range(p[f'W{s_}'] * 24 // kp, min((D + AHEAD[f'W{s_}']) * 24 // kp, n_of(kp, H))):
                G.w_split(s_, i)
                G.k_split(f'K{s_}', i)
        for i in range(p['A6'] * 4, min((D + AHEAD['A6']) * 4, H // 6)):
            G.amp(i)
        h1 = min((D + AHEAD['DF']) * 24, H)
        if p['DF'] * 24 < h1:
            self.hourly(p['DF'] * 24, h1, min((D + AHEAD['W5']) * 24, H), A, ts, y)
        low = (A['v'] < CALM) & (torch.arange(H, device=dev)[None] < 24 * self.ndy[y][:, None])
        Cg = low[:, a * 144:e * 144].sum(1).double()
        back = b > 0 and p['DF'] < 6 * a
        Cp = low[:, int(BSEG[b - 1]) * 144:a * 144].sum(1).double() if back else None
        self.natt += B
        return A, Cg, Cp

    def hourly(self, h0n, h1n, hk, A, ts, y):
        """hours [h0n, h1n) from the 3-h means known to hour hk; the segment before h0n is held at its accepted values in every denoising step."""
        st, B, know = self.st, len(y), hk // 3
        s0, s1 = max(h0n // 144 - 1, 0), min(-(-hk // 144), N6)
        kn = torch.zeros(B, N6, 6, device=dev)                            # 24-d statistics of the generated 3-h means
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
        line = torch.tensor(DR.interp_means(V3[:, :know].cpu().numpy(), 3), dtype=torch.float32, device=dev)[:, h0:hk]      # the smooth line
        V3r = ts.hk[3][:, h0 // 3:know, 0].repeat_interleave(3, 1)
        g = DR.gline(line, V3r)
        cond = torch.cat([cond2(sl, self.G.ARN, cs[:, h0:h0 + hw])[..., :hk - h0], DR.fchan(line)[:, None]], 1)
        a, b, sx, sr = h0n - h0, h1n - h0, self.sdx, self.sdr
        for k in range(0, B, DFB):
            z = slice(k, k + DFB)
            held = None
            if a > 0:
                x0 = A['x0'][z, :, h0:h0n]
                held = torch.stack([(x0[:, 0] * sx[0] - g[z, :a]) / sr[0], x0[:, 1] * sx[1] / sr[1]], 1)
            d, dk, _ = DR.sample_dr(self.dr, cond[z], cs[z, h0:hk], sr, g[z], A['x'][z, :, h0:hk], DFSTEPS, held)
            A['x0'][z, 0, h0n:h1n], A['x0'][z, 1, h0n:h1n] = d[:, a:b] / sx[0], dk[:, a:b] / sx[1]
            X = ts.hk[3][z, h0n // 3:h1n // 3]
            k3 = torch.where(X[..., 2] > 0, X[..., 1] / X[..., 2].clamp_min(1e-6), torch.zeros_like(X[..., 1])).repeat_interleave(3, 1)
            A['v'][z, h0n:h1n] = X[..., 0].repeat_interleave(3, 1) * (1 + d[:, a:b])
            A['ghi'][z, h0n:h1n] = k3 * (1 + dk[:, a:b]) * cs[z, h0n:h1n]

    # -------------------------------------------------------- the year
    def run(self):
        t0, Cs, N, L = time.time(), self.Cs, self.N, self.log
        self.fails = self.natt = 0
        tot = Cs.sum(1)
        for b in range(NBLK):
            self.base = {k: v.clone() for k, v in self.A.items()}
            C0 = self.Cgen.clone()
            cum = (self.Cgen[:, :b] - Cs[:, :b]).sum(1)
            pend, tried = torch.arange(N, device=dev), 0
            best = torch.full((N,), float('inf'), dtype=torch.float64, device=dev)
            while len(pend) and tried < TRYMAX:
                first = tried == 0 and b > 0
                k = 1 if first else max(1, min(KMAX, TRYMAX - tried, SLOTS // len(pend)))                       # attempts side by side
                left, per = [], max(1, SLOTS // k)
                for q in range(0, len(pend), per):
                    rr = pend[q:q + per]
                    r = rr.repeat_interleave(k)
                    A, Cg, Cp = self.attempt(b, r, 'cont' if first else 'again')
                    eb = (Cg - Cs[r, b]).abs()
                    ec = cum[r] + Cg - Cs[r, b]
                    if Cp is not None:
                        eb = torch.maximum(eb, (Cp - Cs[r, b - 1]).abs())
                        ec = ec + Cp - C0[r, b - 1]
                    tb, tc = TOL_BLOCK * tot[r] / 12, TOL_CUM * tot[r]
                    good = ((eb <= tb) & (ec.abs() <= tc)).view(-1, k)
                    crit = torch.maximum(eb / tb, ec.abs() / tc).view(-1, k)
                    anyg = good.any(1)
                    s = torch.where(anyg, good.float().argmax(1), crit.argmin(1))                             # the first one that passes, else the nearest
                    sl = torch.arange(len(rr), device=dev) * k + s
                    val = crit.gather(1, s[:, None]).squeeze(1)
                    upd = anyg | (val < best[rr])
                    best[rr] = torch.where(upd, val, best[rr])
                    if upd.any():
                        u, v = rr[upd], sl[upd]
                        for n, t in self.A.items():
                            t[u] = A[n][v]
                        self.Cgen[u, b] = Cg[v]
                        if Cp is not None:
                            self.Cgen[u, b - 1] = Cp[v]
                            L['ok'][u.cpu().numpy(), b - 1] = ((Cp - Cs[r, b - 1]).abs() <= tb)[v].cpu().numpy()
                    R = rr.cpu().numpy()
                    if tried == 0:
                        L['first_ok'][R, b] = good[:, 0].cpu().numpy()
                    L['tries'][R, b] += torch.where(anyg, s + 1, torch.full_like(s, k)).cpu().numpy()
                    L['ok'][R, b] = anyg.cpu().numpy()
                    left.append(rr[~anyg])
                    del A
                tried += k
                pend = torch.cat(left)
            print(f'block {b + 1}/12 {time.time() - t0:.0f}s attempts per year: mean {L["tries"][:, b].mean():.2f} max {L["tries"][:, b].max()},',
                  f'first one passed {L["first_ok"][:, b].mean():.2f}, not passed {int((~L["ok"][:, b]).sum())}/{N}', flush=True)
        return self
