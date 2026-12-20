"""B3 (task 2026-12-11, round 3): smooth-by-default coordinates, down pass only.

Top (6 d -> 1 d, wind): u = days - m6, SS = 6 s6^2; DCT-II basis phi_1..phi_5 (phi_1 rising);
  tau1 = g c1 / sqrt(SS), tau_k = c_k / sqrt(SS - sum_{j<k} c_j^2) (k = 2..4), sig5 = sign(c5); g = sign(m6_next - m6_prev) (+1 if 0 / missing).
Lower wind splits (1 d -> 12 h -> 6 h -> 3 h): f_base = 1/2 - (p_R - p_L) / (16 p) clipped [.05, .95]; r = logit(f) - logit(f_base).
k splits: B2 share tokens.  A6: B2.  AR-last: A3 (RMS of d in a 3 h segment), theta3 (angle on e1, e2).
B3-c: calm-hour tree. Year -> 6-d segments (TopNet, token 'CY', relative inputs, random intervals in training);
  6 d -> 3 d -> 1 d -> 12 h -> 6 h -> 3 h (lower net, C1..C5). Token = position of N_a in [max(0, N - H_b), min(N, H_a)];
  N <= 8: integer class (coarse head), else two-step bins of the position fraction.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from b1.b2core import A6_EPS, Bins2, _seg2, a6_of, derived_fw, pstart
from b1.core import CALM, CANON, KI, LEVEL_OF, NB, SPL, ARBlock, agg, children, n_of

_n = np.arange(6)
PHI = np.stack([np.sqrt(2 / 6) * np.cos(np.pi * (_n + .5) * k / 6) for k in range(1, 6)])
PHI[0] *= -1                                     # phi_1: last day above the first (rising)
E1 = np.array([1., -1., 0.]) / np.sqrt(2)
E2 = np.array([1., 1., -2.]) / np.sqrt(6)
FB_LO, FB_HI, F_EPS = .05, .95, 1e-3
SMALLN = 8
CN_KINDS = [144, 72, 48, 24, 12, 6, 3]
TOPT = ['T1', 'T2', 'T3', 'T4', 'S5', 'CY']
LOWT = ['K1', 'K2a', 'K2b', 'W3', 'K3', 'W4', 'K4', 'W5', 'K5', 'A6', 'A3', 'TH3', 'C1', 'C2a', 'C2b', 'C3', 'C4', 'C5']
LI = {t: n for n, t in enumerate(LOWT)}
TI_TOP = {t: n for n, t in enumerate(TOPT)}
SPLIT3 = {'K1': (0, 1), 'K2a': (1, 1), 'K2b': (2, 1), 'W3': (3, 0), 'K3': (3, 1), 'W4': (4, 0), 'K4': (4, 1), 'W5': (5, 0),
          'K5': (5, 1), 'C1': (0, 2), 'C2a': (1, 2), 'C2b': (2, 2), 'C3': (3, 2), 'C4': (4, 2), 'C5': (5, 2)}
CALMT = ['C1', 'C2a', 'C2b', 'C3', 'C4', 'C5']
TOPREG = ['K1', 'K2a', 'K2b', 'C1', 'C2a', 'C2b']     # tokens drawn inside the 6-d loop
FEAT3, NQ3, ROLES3 = 32, 28, 10
FEATT, ROLEST = 24, 13


def klen(K):
    return 48 if K == 48 else 2 if K == 2 else K


def logit(x):
    return np.log(x) - np.log1p(-x)


# ---------------------------------------------------------------- top tokens (numpy)
def g_sign(m6):
    prev = np.r_[np.nan, m6[:-1]]
    nxt = np.r_[m6[1:], np.nan]
    dd = nxt - prev
    return np.where(np.isfinite(dd) & (dd != 0), np.sign(np.nan_to_num(dd)), 1.)


def top_tokens(days, m6, g):
    u = days - m6[:, None]
    c = u @ PHI.T
    rem = (u ** 2).sum(1)
    tau, ok = np.zeros((len(m6), 4)), np.zeros((len(m6), 4), bool)
    for k in range(4):
        ok[:, k] = rem > 1e-8
        t = np.where(ok[:, k], c[:, k] / np.sqrt(np.where(ok[:, k], rem, 1)), 0.)
        tau[:, k] = np.clip(t * (g if k == 0 else 1), -1, 1)
        rem = np.clip(rem - c[:, k] ** 2, 0, None)
    ok5 = rem > 1e-8
    sig = np.where(c[:, 4] < 0, -1., 1.)
    return tau, ok, sig, ok5


def top_days_np(m6, SS, tau, sig, g):
    rem = np.clip(SS, 0, None).astype(np.float64)
    cs = []
    for k in range(4):
        ck = tau[:, k] * (g if k == 0 else 1) * np.sqrt(rem)
        cs.append(ck)
        rem = np.clip(rem - ck ** 2, 0, None)
    cs.append(sig * np.sqrt(rem))
    return m6[:, None] + np.stack(cs, 1) @ PHI


def top_days(m6, SS, tau, sig, g):
    """torch: m6, SS, sig, g (B,), tau (B, 4) -> (B, 6)."""
    rem = SS.clamp_min(0)
    cs = []
    for k in range(4):
        ck = tau[:, k] * (g if k == 0 else 1) * rem.sqrt()
        cs.append(ck)
        rem = (rem - ck ** 2).clamp_min(0)
    cs.append(sig * rem.sqrt())
    return m6[:, None] + torch.stack(cs, 1) @ torch.tensor(PHI, dtype=m6.dtype, device=m6.device)


# ---------------------------------------------------------------- residual r (lower wind splits)
def rbase_np(Vp):
    n = len(Vp)
    pL, pR = np.r_[Vp[:1], Vp[:-1]], np.r_[Vp[1:], Vp[-1:]]
    ok = Vp > 0
    fb = np.where(ok, .5 - (pR - pL) / (16 * np.where(ok, Vp, 1)), .5).clip(FB_LO, FB_HI)
    dpn = np.where(ok, (pR - pL) / np.where(ok, Vp, 1), 0.).clip(-10, 10)
    return fb, dpn, ok


def r_of(f, fb):
    return logit(np.clip(f, F_EPS, 1 - F_EPS)) - logit(fb)


def rbase(ts, kp, b, i):
    """torch: base share and (p_R - p_L) / p at parent level kp (parent level complete)."""
    Vp = ts.hk[kp][..., 0]
    n = torch.div(ts.nh[b], kp, rounding_mode='floor')
    p = Vp[b, i]
    pL = torch.where(i > 0, Vp[b, (i - 1).clamp(min=0)], p)
    pR = torch.where(i + 1 < n, Vp[b, (i + 1).clamp(max=Vp.shape[1] - 1)], p)
    ok = p > 0
    fb = torch.where(ok, .5 - (pR - pL) / (16 * p.clamp_min(1e-6)), torch.full_like(p, .5)).clamp(FB_LO, FB_HI)
    dpn = torch.where(ok, (pR - pL) / p.clamp_min(1e-6), torch.zeros_like(p)).clamp(-10, 10)
    return p, fb, dpn


# ---------------------------------------------------------------- calm tokens
def calm_tok(N, Na, Ha, Hb):
    lo, hi = np.maximum(0, N - Hb), np.minimum(N, Ha)
    ok = hi > lo
    frac = np.where(ok, (Na - lo) / np.where(ok, hi - lo, 1), 0.)
    return frac, ok, N <= SMALLN, (Na - lo).astype(np.int64)


def calm_decode(N, Ha, Hb, small, c, x):
    """torch: N (B,) totals, x fraction (two-step decode), c coarse class (small: integer class) -> N_a."""
    lo, hi = (N - Hb).clamp_min(0), torch.minimum(N, torch.as_tensor(Ha, dtype=N.dtype, device=N.device))
    Na = torch.where(small, lo + c.to(N.dtype), lo + torch.round(x * (hi - lo)))
    return torch.minimum(torch.maximum(Na, lo), hi)


def cy_split(L):
    return (L + 1) // 2


# ---------------------------------------------------------------- AR-last
def a3_tokens(v, V3):
    r = np.repeat(V3, 3)[:len(v)]
    d = np.where(r > 0, v / np.where(r > 0, r, 1) - 1, 0.).reshape(-1, 3)
    A3 = np.sqrt((d ** 2).mean(1))
    th = np.arctan2(d @ E2, d @ E1) % (2 * np.pi)
    return A3, th, V3 > 0, (V3 > 0) & (A3 > 1e-6)


def a3_d(A3, th):
    """torch -> d (B, 3)."""
    e1, e2 = (torch.tensor(e, dtype=A3.dtype, device=A3.device) for e in (E1, E2))
    return math.sqrt(3) * A3[:, None] * (torch.cos(th)[:, None] * e1 + torch.sin(th)[:, None] * e2)


# ---------------------------------------------------------------- per-sequence real tokens
def b3_real(q):
    H = q['H']
    h, f = q['h'], q['f']
    n6 = H // 144
    m6 = h[144]['V']
    days = h[24]['V'].reshape(n6, 6)
    g = g_sign(m6)
    tau, okt, sig, ok5 = top_tokens(days, m6, g)
    calm = (q['v'] < CALM).astype(np.float64)
    cn = {K: agg(calm, K) for K in CN_KINDS}
    tok = {}
    for t, (s, var) in SPLIT3.items():
        name, kp, ka, kb, w = SPL[s]
        if var == 0:
            fb, dpn, ok = rbase_np(h[kp]['V'])
            tok[t] = dict(x=r_of(f[s]['fw'], fb), ok=ok, fb=fb, dpn=dpn)
        elif var == 1:
            tok[t] = dict(x=f[s]['fk'], ok=f[s]['k_ok'])
        else:
            i = np.arange(len(cn[kp]))
            (ka_, ia), (kb_, ib) = children(s, i)
            frac, ok, small, cls = calm_tok(cn[kp], cn[ka_][ia], klen(ka_), klen(kb_))
            tok[t] = dict(x=frac, ok=ok, small=small, cls=cls)
    A6 = a6_of(q['v'], h[3]['V'])
    tok['A6'] = dict(x=A6, ok=np.ones(len(A6), bool))
    A3, th, oka, okth = a3_tokens(q['v'], h[3]['V'])
    tok['A3'] = dict(x=A3, ok=oka)
    tok['TH3'] = dict(x=th, ok=okth)
    for k in range(4):
        tok[f'T{k + 1}'] = dict(x=tau[:, k], ok=okt[:, k])
    tok['S5'] = dict(x=(sig > 0).astype(np.float64), ok=ok5, small=np.ones(n6, bool), cls=(sig > 0).astype(np.int64))
    q['b3'] = dict(tok=tok, g=g, cn=cn, tau=tau, sig=sig, A6=A6, A3=A3, th3=th, Ntot=float(calm.sum()))


def fit_bins3(seqs, cy_fracs):
    bins = {}
    for t in TOPT + LOWT:
        if t in ('S5', 'CY'):
            continue
        xs = []
        for q in seqs:
            d = q['b3']['tok'][t]
            m = d['ok'] & ~d.get('small', np.zeros(len(d['ok']), bool))
            xs.append(d['x'][m])
        x = np.concatenate(xs)
        bins[t] = Bins2(x if len(x) else np.linspace(0, 1, 1025))      # C5: N <= 6, always integer classes
    bins['CY'] = Bins2(cy_fracs)
    return bins


def targets_np(bins, t, d, sel):
    """coarse / fine targets for the entries sel of token dict d (fine = -100 where not used)."""
    x = d['x'][sel]
    if t == 'S5':
        return d['cls'][sel], np.full(len(x), -100)
    small = d['small'][sel] if 'small' in d else np.zeros(len(x), bool)
    c = bins[t].coarse(x)
    f = bins[t].fine(x, c)
    if 'small' in d:
        c = np.where(small, d['cls'][sel], c)
        f = np.where(small, -100, f)
    return c, f


# ---------------------------------------------------------------- torch state
class TState3:
    def __init__(self, base, seqs, dev, real=True):
        self.__dict__.update(base.__dict__)
        n6 = self.given.shape[1]
        Hm = self.doya.shape[1]
        P = lambda arrs, n: torch.tensor(np.stack([np.pad(a, [(0, n - len(a))] + [(0, 0)] * (a.ndim - 1)) for a in arrs]),
                                         dtype=torch.float32, device=dev)
        Z = lambda *s: torch.zeros(self.B, *s, device=dev)
        b3 = [q['b3'] for q in seqs]
        self.s6raw = P([q['given'][:, 0] for q in seqs], n6)
        self.SS = 6 * self.s6raw ** 2
        self.g = P([b['g'] for b in b3], n6)
        self.tau = P([b['tau'] for b in b3], n6) if real else Z(n6, 4)
        self.sig = P([b['sig'] for b in b3], n6) if real else Z(n6)
        n6h, n3 = Hm // 6, Hm // 3
        self.A6 = P([b['A6'] for b in b3], n6h) if real else Z(n6h)
        self.A3 = P([b['A3'] for b in b3], n3) if real else Z(n3)
        self.cn = {K: (P([b['cn'][K] for b in b3], n_of(K, Hm)) if real else Z(n_of(K, Hm))) for K in CN_KINDS}
        self.Ntot = torch.tensor([b['Ntot'] for b in b3], dtype=torch.float32, device=dev)
        self.m6raw = self.hk[144][..., 0].clone()
        self.calm_on = False


def cfrac(ts, K, b, j):
    return ts.cn[K][b, j] / klen(K)


def seg3(ts, K, b, jj, ctr, tc, Kl):
    x = _seg2(ts.hk[K][b, jj], ctr, tc, Kl)
    c = cfrac(ts, K, b, jj) if (ts.calm_on and K in ts.cn) else torch.zeros_like(x[:, 0])
    return torch.cat([x, c[:, None]], -1)


def geom3(typ, i):
    """kp, ca (child level of the left neighbours), ia, coarse kinds, level."""
    if typ == 'A6':
        return 6, 3, 2 * i, [K for K in CANON if K > 3], 5
    if typ in ('A3', 'TH3'):
        return 3, 3, i, [], 6
    s, var = SPLIT3[typ]
    kp = SPL[s][1]
    (ka, ia), _ = children(s, i)
    return kp, ka, ia, [K for K in CANON if K > ka], LEVEL_OF[s]


def qfeat3(ts, typ, b, i, a6):
    Q, dev = len(b), ts.dev
    qf = torch.zeros(Q, NQ3, device=dev)
    co = float(ts.calm_on)
    if typ == 'A6':
        qf[:, 0] = (ts.hk[3][b, 2 * i, 0] - 5) / 3
        qf[:, 1] = (ts.hk[3][b, 2 * i + 1, 0] - 5) / 3
        for d in range(1, 5):
            jj = i - d
            ok = (jj >= 0).float()
            qf[:, 1 + d] = (torch.log(ts.A6[b, jj.clamp(min=0)] + A6_EPS) - a6[0]) / a6[1] * ok
        qf[:, 6] = co * cfrac(ts, 6, b, i)
        qf[:, 7] = co * cfrac(ts, 3, b, 2 * i)
        qf[:, 8] = co * cfrac(ts, 3, b, 2 * i + 1)
        return qf
    if typ in ('A3', 'TH3'):
        V1, V3 = ts.hk[1][..., 0], ts.hk[3][..., 0]
        n3 = torch.div(ts.nh[b], 3, rounding_mode='floor')
        for k, d in enumerate((2, 1)):
            j = i - d
            ok = (j >= 0).float()
            jj = j.clamp(min=0)
            hrs = V1[b[:, None], 3 * jj[:, None] + torch.arange(3, device=dev)]
            m = V3[b, jj]
            qf[:, 3 * k:3 * k + 3] = (hrs - 5) / 3 * ok[:, None]
            qf[:, 6 + 3 * k:9 + 3 * k] = torch.where(m[:, None] > 0, hrs / m.clamp_min(1e-6)[:, None] - 1, torch.zeros_like(hrs)) * ok[:, None]
            qf[:, 12 + k] = ok
        okl, okr = (i > 0).float(), (i + 1 < n3).float()
        qf[:, 14] = (V3[b, (i - 1).clamp(min=0)] - 5) / 3 * okl
        qf[:, 15] = (V3[b, (i + 1).clamp(max=V3.shape[1] - 1)] - 5) / 3 * okr
        qf[:, 16], qf[:, 17] = okl, okr
        qf[:, 18] = (V3[b, i] - 5) / 3
        qf[:, 19] = co * cfrac(ts, 3, b, i)
        if typ == 'TH3':
            qf[:, 20] = 4 * ts.A3[b, i]
            qf[:, 21] = 1.
        return qf
    s, var = SPLIT3[typ]
    name, kp, ka, kb, w = SPL[s]
    (ka_, ia), (kb_, ib) = children(s, i)
    qf[:, 0] = w
    qf[:, 1] = LEVEL_OF[s] / 6
    if var == 0:
        p, fb, dpn = rbase(ts, kp, b, i)
        qf[:, 2], qf[:, 3], qf[:, 4] = fb, torch.log(fb / (1 - fb)), dpn / 2
    elif var == 1:
        P = ts.hk[kp][b, i]
        A, Bc = ts.hk[ka_][b, ia], ts.hk[kb_][b, ib]
        qf[:, 5] = torch.where(P[:, 2] > 0, A[:, 2] / P[:, 2].clamp_min(1e-6), torch.zeros_like(P[:, 2]))
        qf[:, 6] = derived_fw(ts, s, b, i)
        qf[:, 7], qf[:, 8] = (A[:, 2] > 0).float(), (Bc[:, 2] > 0).float()
    else:
        N = ts.cn[kp][b, i]
        Ha, Hb = klen(ka_), klen(kb_)
        lo, hi = (N - Hb).clamp_min(0), torch.clamp(N, max=Ha)
        qf[:, 9] = N / klen(kp)
        qf[:, 10], qf[:, 11] = lo / Ha, hi / Ha
        qf[:, 12] = (N <= SMALLN).float()
        qf[:, 13] = torch.where(N <= SMALLN, N / SMALLN, torch.zeros_like(N))
        qf[:, 14] = Ha / klen(kp)
    if var in (0, 1) and ts.calm_on:
        qf[:, 15] = cfrac(ts, kp, b, i)
        qf[:, 16] = cfrac(ts, ka_, b, ia)
        qf[:, 17] = cfrac(ts, kb_, b, ib)
    return qf


def build3(ts, typ, b, i, drop=None, a6=(0., 1.)):
    """lower-net tokens: query, parent, coarse levels (+-2), left 4 at the child level, given. Mask True = ignore."""
    kp, ca, ia, coarse, lvl = geom3(typ, i)
    Q, dev = len(b), ts.dev
    plen = klen(kp)
    tc = pstart(kp, i).float() + plen / 2
    tci = tc.long().clamp(max=ts.doya.shape[1] - 1)
    F0 = torch.zeros(Q, dtype=torch.bool, device=dev)
    toks, masks = [None], [F0]
    top = typ in TOPREG
    ctop = typ in ('C1', 'C2a', 'C2b')
    horizon = (torch.div(tc, 144, rounding_mode='floor') + 1) * 144
    par = seg3(ts, kp, b, i, tc, tc, plen)
    if ctop:                         # wind / k below 6 d not drawn yet: keep only calm fraction and time
        par = par * torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1.], device=dev)
    toks.append(par), masks.append(F0)
    for K in CANON:
        for d in (-2, -1, 0, 1, 2):
            j = torch.div(tc, K, rounding_mode='floor').long() + d
            ok = (j >= 0) & ((j + 1) * K <= ts.nh[b]) & torch.tensor(K in coarse, device=dev)
            if top and K < 144:
                ok = ok & ((j + 1) * K <= horizon) & torch.tensor(not ctop, device=dev)
            jj = j.clamp(0, ts.hk[K].shape[1] - 1)
            toks.append(seg3(ts, K, b, jj, jj.float() * K + K / 2, tc, K)), masks.append(~ok)
    for d in (1, 2, 3, 4):
        j = ia - d
        jj = j.clamp(min=0)
        ok = (j >= 0) & torch.tensor(typ not in ('A3', 'TH3'), device=dev)
        toks.append(seg3(ts, ca, b, jj, jj.float() * ca + ca / 2, tc, ca)), masks.append(~ok)
    j6 = torch.div(tc, 144, rounding_mode='floor').long().clamp(max=ts.given.shape[1] - 1)
    n6 = torch.div(ts.nh[b], 144, rounding_mode='floor')
    gs = []
    for d in (-1, 0, 1):
        j = j6 + d
        ok = ((j >= 0) & (j < n6)).float()[:, None]
        gs.append(ts.given[b, j.clamp(0, ts.given.shape[1] - 1)] * ok)
    dg = drop if drop is not None else torch.zeros(Q, 3, device=dev)
    gfe = torch.cat([torch.cat(gs, -1) * (1 - dg[:, 1:2]), ts.knob[b, j6] * (1 - dg[:, 0:1]), dg[:, :2]], -1)
    toks.append(gfe), masks.append(F0)
    Vp = ts.hk[kp][b, i, 0]
    row = ts.qtab[KI[kp]][ts.doyi[b, tci]]
    qpar = torch.searchsorted(row.contiguous(), Vp[:, None].contiguous()).squeeze(1).float() / 101
    if ctop:
        qpar = torch.zeros_like(qpar)
    tdw, tdk, run = (torch.zeros(Q, device=dev) for _ in range(3))
    if lvl >= 3:
        day = torch.div(tc, 24, rounding_mode='floor').long()
        sw, sk_, cnt = 0, 0, 0
        for K in (12, 6, 3):
            if K < ca:
                continue
            n = 24 // K
            idx = day[:, None] * n + torch.arange(n, device=dev)
            m = torch.ones_like(idx, dtype=torch.float32) if K > ca else (idx < ia[:, None]).float()
            X = ts.hk[K][b[:, None], idx]
            sw, sk_, cnt = sw + (X[..., 3] * m).sum(1), sk_ + (X[..., 4] * m).sum(1), cnt + m.sum(1)
        tdw, tdk = 4 * sw / cnt.clamp_min(1), 4 * sk_ / cnt.clamp_min(1)
        run = ts.run[b, day.clamp(max=ts.run.shape[1] - 1)]
    e = torch.stack([qpar, tdw, tdk, run], -1) * (1 - dg[:, 2:3])
    qf = qfeat3(ts, typ, b, i, a6)
    qf[:, 27] = dg[:, 2]
    toks[0] = torch.cat([qf, e], -1)
    x = torch.stack([F.pad(t, (0, FEAT3 - t.shape[-1])) for t in toks], 1)
    role = torch.tensor([0, 1] + [2 + c for c in range(6) for _ in range(5)] + [8] * 4 + [9], device=dev)
    dy, hr = ts.doya[b, tci], 2 * math.pi * tc / 24
    cond = torch.stack([torch.sin(dy), torch.cos(dy), torch.sin(2 * dy), torch.cos(2 * dy),
                        torch.sin(hr), torch.cos(hr), torch.sin(2 * hr), torch.cos(2 * hr)], -1)
    return x, role, torch.stack(masks, 1), cond


# ---------------------------------------------------------------- TopNet tokens
def build_top(ts, typ, b, j, drop=None):
    """tau / sig5 tokens of 6-d segment j. Tokens: query, segments j-4..j+4 (given), previous segment's days, knob,
    this segment's daily calm fractions (B3-c)."""
    Q, dev = len(b), ts.dev
    n6 = torch.div(ts.nh[b], 144, rounding_mode='floor')
    F0 = torch.zeros(Q, dtype=torch.bool, device=dev)
    dg = drop if drop is not None else torch.zeros(Q, 2, device=dev)
    toks, masks = [None], [F0]
    co = float(ts.calm_on)
    N6 = ts.given.shape[1]
    for d in range(-4, 5):
        jj = j + d
        ok = (jj >= 0) & (jj < n6)
        jc = jj.clamp(0, N6 - 1)
        X = ts.hk[144][b, jc]
        k6 = torch.where(X[:, 2] > 0, X[:, 1] / X[:, 2].clamp_min(1e-6), torch.zeros_like(X[:, 1]))
        G = ts.given[b, jc] * (1 - dg[:, 1:2])
        z = torch.zeros_like(k6) + d / 4
        toks.append(torch.stack([(ts.m6raw[b, jc] - 5) / 3, G[:, 0], k6, G[:, 1], z, (z == 0).float(),
                                 co * cfrac(ts, 144, b, jc), ts.g[b, jc]], -1))
        masks.append(~ok)
    jp = (j - 1).clamp(min=0)
    dp = ts.hk[24][b[:, None], 6 * jp[:, None] + torch.arange(6, device=dev), 0]
    mp = ts.m6raw[b, jp][:, None]
    sp = ts.s6raw[b, jp][:, None].clamp_min(.1)
    toks.append(torch.cat([(dp - 5) / 3, (dp - mp) / sp], -1)), masks.append(j < 1)
    toks.append(ts.knob[b, j.clamp(max=N6 - 1)] * (1 - dg[:, 0:1])), masks.append(F0)
    cd = ts.cn[24][b[:, None], 6 * j[:, None] + torch.arange(6, device=dev)] / 24
    toks.append(cd * co), masks.append(torch.full((Q,), not ts.calm_on, device=dev))
    n = TI_TOP[typ]
    qf = torch.zeros(Q, 16, device=dev)
    T = ts.tau[b, j]
    known = (torch.arange(4, device=dev) < n).float()
    qf[:, 0:4] = T * known
    qf[:, 4] = ts.g[b, j]
    qf[:, 5] = (ts.m6raw[b, j] - 5) / 3
    qf[:, 6] = ts.s6raw[b, j] / 3
    qf[:, 7] = co * cfrac(ts, 144, b, j)
    qf[:, 8:10] = dg
    toks[0] = qf
    x = torch.stack([F.pad(t, (0, FEATT - t.shape[-1])) for t in toks], 1)
    role = torch.cat([torch.tensor([0], device=dev), 1 + torch.arange(9, device=dev), torch.tensor([10, 11, 12], device=dev)])
    tci = (144 * j + 72).clamp(max=ts.doya.shape[1] - 1)
    dy = ts.doya[b, tci]
    cond = torch.stack([torch.sin(dy), torch.cos(dy), torch.sin(2 * dy), torch.cos(2 * dy)], -1)
    return x, role, torch.stack(masks, 1), cond


class CYData:
    """per-sequence cumulative sums over 6-d segments for the year calm tree (raw m6, s6, calm hours, doy angle)."""

    def __init__(self, seqs, dev):
        n6 = max(q['H'] // 144 for q in seqs)
        P = lambda f: torch.tensor(np.stack([np.pad(np.r_[0, np.cumsum(f(q))], (0, n6 - q['H'] // 144))
                                             for q in seqs]), dtype=torch.float64, device=dev)
        self.cm = P(lambda q: q['h'][144]['V'])
        self.cs = P(lambda q: q['given'][:, 0])
        self.cc = P(lambda q: q['b3']['cn'][144])
        self.doy = torch.tensor(np.stack([np.pad(q['doya'][72::144], (0, n6 - q['H'] // 144)) for q in seqs]),
                                dtype=torch.float32, device=dev)
        self.n6 = torch.tensor([q['H'] // 144 for q in seqs], device=dev)
        self.dev = dev

    def rand(self, n, gen, Lmax=61):
        b = torch.randint(0, len(self.n6), (n,), device=self.dev, generator=gen)
        Lm = self.n6[b].clamp(max=Lmax)
        L = 2 + (torch.rand(n, device=self.dev, generator=gen) * (Lm - 1).float()).long()
        a = (torch.rand(n, device=self.dev, generator=gen) * (self.n6[b] - L + 1).float()).long()
        return b, a, L

    def stats(self, b, a, L, N=None):
        """-> query features (Q, FEATT), cond (Q, 4), N, Na (real), Ha, Hb (hours)."""
        La = cy_split(L)
        m = lambda c, x, y: (c[b, y] - c[b, x]).float()
        e = a + L
        h = a + La
        Np = m(self.cc, a, e) if N is None else N
        Na = m(self.cc, a, h)
        mP, mA, mB = m(self.cm, a, e) / L, m(self.cm, a, h) / La, m(self.cm, h, e) / (L - La)
        sP, sA, sB = m(self.cs, a, e) / L, m(self.cs, a, h) / La, m(self.cs, h, e) / (L - La)
        Ha, Hb = 144 * La.float(), 144 * (L - La).float()
        dA = self.doy[b, torch.div(a + h - 1, 2, rounding_mode='floor').clamp(max=self.doy.shape[1] - 1)]
        dB = self.doy[b, torch.div(h + e - 1, 2, rounding_mode='floor').clamp(max=self.doy.shape[1] - 1)]
        dP = self.doy[b, torch.div(a + e - 1, 2, rounding_mode='floor').clamp(max=self.doy.shape[1] - 1)]
        lo, hi = (Np - Hb).clamp_min(0), torch.minimum(Np, Ha)
        qf = torch.stack([Np / (Ha + Hb), torch.log2(L.float()) / 6, La.float() / L.float(), mA / mP.clamp_min(1e-3),
                          mB / mP.clamp_min(1e-3), sA / sP.clamp_min(1e-3), sB / sP.clamp_min(1e-3),
                          torch.sin(dA), torch.cos(dA), torch.sin(dB), torch.cos(dB), (Np <= SMALLN).float(),
                          torch.where(Np <= SMALLN, Np / SMALLN, torch.zeros_like(Np)), lo / Ha, hi / Ha, (mP - 5) / 3], -1)
        cond = torch.stack([torch.sin(dP), torch.cos(dP), torch.sin(2 * dP), torch.cos(2 * dP)], -1)
        return qf, cond, Np, Na, Ha, Hb


def cy_tokens(qf, cond):
    Q, dev = qf.shape[0], qf.device
    x = torch.zeros(Q, ROLEST, FEATT, device=dev)
    x[:, 0, :qf.shape[1]] = qf
    mask = torch.ones(Q, ROLEST, dtype=torch.bool, device=dev)
    mask[:, 0] = False
    role = torch.cat([torch.tensor([0], device=dev), 1 + torch.arange(9, device=dev), torch.tensor([10, 11, 12], device=dev)])
    return x, role, mask, cond


def cy_targets(bins, Np, Na, Ha, Hb):
    lo, hi = (Np - Hb).clamp_min(0), torch.minimum(Np, Ha)
    ok = hi > lo
    small = Np <= SMALLN
    frac = torch.where(ok, (Na - lo) / (hi - lo).clamp_min(1), torch.zeros_like(Na)).cpu().numpy()
    c = bins.coarse(frac)
    f = bins.fine(frac, c)
    cls = (Na - lo).long()
    dev = Np.device
    c = torch.where(small, cls, torch.tensor(c, device=dev))
    f = torch.where(small, torch.full_like(cls, -100), torch.tensor(f, device=dev))
    return c, f, ok


# ---------------------------------------------------------------- networks
class Net3(nn.Module):
    def __init__(self, feat, nroles, ntypes, ncond, d=96, heads=4, nblk=3, p=0.1):
        super().__init__()
        self.inp = nn.Linear(feat, d)
        self.role = nn.Embedding(nroles, d)
        self.cin = nn.Sequential(nn.Linear(ncond, d), nn.SiLU(), nn.Linear(d, d))
        self.e_type = nn.Embedding(ntypes, d)
        self.blocks = nn.ModuleList([ARBlock(d, heads, p) for _ in range(nblk)])
        self.ln = nn.LayerNorm(d)
        self.head_c = nn.Linear(d, NB)
        self.e_c = nn.Embedding(NB, d)
        self.head_f = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, NB))

    def trunk(self, x, role, mask, cond, typ):
        h = self.inp(x) + self.role(role)[None]
        c = F.silu(self.cin(cond) + self.e_type(typ))
        for blk in self.blocks:
            h = blk(h, c, mask)
        return self.ln(h[:, 0])

    def fine(self, hq, cbin):
        return self.head_f(hq + self.e_c(cbin))

    def forward(self, x, role, mask, cond, typ, cbin):
        hq = self.trunk(x, role, mask, cond, typ)
        return self.head_c(hq), self.fine(hq, cbin.clamp_min(0))


def AR3():
    return Net3(FEAT3, ROLES3, len(LOWT), 8)


def TopNet():
    return Net3(FEATT, ROLEST, len(TOPT), 4, d=64, heads=4, nblk=2, p=0.2)
