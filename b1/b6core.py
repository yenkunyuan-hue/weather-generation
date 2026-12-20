"""Shared pieces of the splits below the daily mean: normalisers, diurnal model M as torch features, z tokens, inputs of the split networks
(b3core.build3 + outputs of M), statistics of the boundary weight."""
import copy
import json
import math
import os
import pickle

import numpy as np
import torch

import b1.b6_m as BM
from b1.b2core import Bins2
from b1.b3core import F_EPS, build3
from b1.core import SPL, children
from b1.prep import OUT

MFILE = os.environ.get('B6_MFILE', 'b6_M_v3.pt')
WS = {3: 24, 4: 12, 5: 6}                 # wind split -> parent kind
WT = {'W3': 3, 'W4': 4, 'W5': 5}
NCOND6 = 20                               # 8 time + 4 hour x doy products + 8 site descriptor (zeros)
GROUPS = {'W3': ['W3'], 'W4': ['W4'], 'W5': ['W5'], 'A6': ['A6'], 'K': ['K1', 'K2a', 'K2b', 'K3', 'K4', 'K5']}
LOW_TYPES = ['K1', 'K2a', 'K2b', 'W3', 'K3', 'W4', 'K4', 'W5', 'K5', 'A6']


def group_of(typ):
    for g, v in GROUPS.items():
        if typ in v:
            return g
    return 'TOP'


def site_stats():
    return json.load(open(f'{OUT}/b6_site_stats.json'))


# ---------------------------------------------------------------- M
def load_m(dev='cpu'):
    ck = torch.load(f'{OUT}/{MFILE}', map_location='cpu')
    mv, nf = ck.get('mv', 1), ck.get('nf', 21)
    BM.MV, BM.NF = mv, nf
    m = BM.M(ck['ls0'])
    if nf != m.net[0].in_features:
        m.net[0] = torch.nn.Linear(nf, m.net[0].out_features)
    m.load_state_dict(ck['sd'])
    m.mv, m.nf = mv, nf
    return m.to(dev).eval()


def m_np(m, K, Vp, V24, t0, st):
    """numpy: mu, log sigma of every split at parent level K."""
    BM.MV, BM.NF = m.mv, m.nf
    X, lb, *_ = BM.feats(K, Vp, V24, t0, st)
    dev = next(m.parameters()).device
    with torch.no_grad():
        mu, ls = m(torch.tensor(X, dtype=torch.float32, device=dev), torch.tensor(lb, dtype=torch.float32, device=dev))
    return mu.double().cpu().numpy(), ls.double().cpu().numpy()


def m_t(m, ts, kp, b, i, st):
    """torch: mu, log sigma (Q,) and (p, pL, pR) for parents i (level kp) of rows b. Same features as b6_m.feats."""
    V = ts.hk[kp][..., 0]
    n = torch.div(ts.nh[b], kp, rounding_mode='floor')
    p = V[b, i]
    pL = torch.where(i > 0, V[b, (i - 1).clamp(min=0)], p)
    pR = torch.where(i + 1 < n, V[b, (i + 1).clamp(max=V.shape[1] - 1)], p)
    per = 24 // kp
    day = torch.div(i, per, rounding_mode='floor')
    tc = (i * kp + kp // 2).clamp(max=ts.doyi.shape[1] - 1)
    a = 2 * math.pi * (ts.doyi[b, tc].double() * 24 + (tc % 24).double()) / (24 * 365.25)
    seg = torch.div(day, 6, rounding_mode='floor').clamp(max=ts.m6raw.shape[1] - 1)
    vm, ds, sl = st['v_mean'], st['d_std'], st['sig_l'][str(kp)]
    Q = len(b)
    X = torch.zeros(Q, m.nf, dtype=torch.float32, device=p.device)
    X[:, BM.LEVELS.index(kp)] = 1
    X[torch.arange(Q, device=p.device), 3 + BM.SLOT0[kp] + i % per] = 1
    X[:, 10:14] = torch.stack([torch.sin(a), torch.cos(a), torch.sin(2 * a), torch.cos(2 * a)], 1).float()
    X[:, 14] = p / vm
    X[:, 15] = ts.hk[24][b, day, 0] / vm
    X[:, 16] = ts.m6raw[b, seg] / vm
    X[:, 17] = ts.s6raw[b, seg] / ds
    X[:, 18], X[:, 19], X[:, 20] = (p - pL) / sl, (pR - p) / sl, (pL - 2 * p + pR) / sl
    if m.mv >= 2:
        X[:, 21:49] = (X[:, 3:10, None] * X[:, None, 10:14]).reshape(Q, 28)
    ok = p > 0
    fb = torch.where(ok, .5 - (pR - pL) / (16 * p.clamp_min(1e-6)), torch.full_like(p, .5)).clamp(.05, .95)
    with torch.no_grad():
        mu, ls = m(X, torch.log(fb / (1 - fb)))
    return mu, ls, p, pL, pR


# ---------------------------------------------------------------- data: z tokens
def z_seq(m, q, st):
    """real z (and mu, log sigma) of the three wind splits of one sequence."""
    out = {}
    V24 = q['h'][24]['V'].astype(np.float64)
    for s, kp in WS.items():
        Vp = q['h'][kp]['V'].astype(np.float64)
        mu, ls = m_np(m, kp, Vp, V24, q['t0'], st)
        f = q['f'][s]['fw']
        ok = Vp > 0
        y = np.log(np.clip(f, F_EPS, 1 - F_EPS) / (1 - np.clip(f, F_EPS, 1 - F_EPS)))
        out[s] = dict(z=np.where(ok, (y - mu) / np.exp(ls), 0.), mu=mu, ls=ls, ok=ok)
    return out


def prep6(d, m, st, cache=True):
    """B4 prep + z tokens for W3 / W4 / W5 (all sequences), z bins fit per level on the train sequences."""
    f = f'{OUT}/b6prep_{MFILE.replace(".pt", "")}.pkl'
    if cache and os.path.exists(f):
        return pickle.load(open(f, 'rb'))
    d = copy.copy(d)
    allq = d['tr'] + d['ho'] + list(d['ev'].values()) + d['yr_tr'] + d['yr_ho']
    seen = set()
    for q in allq:
        if id(q) in seen:
            continue
        seen.add(id(q))
        Z = z_seq(m, q, st)
        q['b6'] = Z
        for t, s in WT.items():
            q['b3']['tok'][t] = dict(x=Z[s]['z'], ok=Z[s]['ok'])
    bins = dict(d['bins3'])
    for t, s in WT.items():
        x = np.concatenate([q['b6'][s]['z'][q['b6'][s]['ok']] for q in d['tr']])
        bins[t] = Bins2(x)
    d['bins6'] = bins
    tmp = f'{f}.{os.getpid()}'
    pickle.dump(d, open(tmp, 'wb'))
    os.replace(tmp, f)
    return d


# ---------------------------------------------------------------- lower-net tokens
def build6(ts, typ, b, i, m, st, drop=None, a6=(0., 1.)):
    x, role, mask, cond = build3(ts, typ, b, i, drop, a6)
    if typ in WT:
        s = WT[typ]
        kp, ka = SPL[s][1], SPL[s][2]
        mu, ls, p, pL, pR = m_t(m, ts, kp, b, i, st)
        sl, sc = st['sig_l'][str(kp)], st['sig_l'][str(ka)]
        (_, ia), _ = children(s, i)
        hasl = ia > 0
        cl = ts.hk[ka][b, (ia - 1).clamp(min=0), 0]
        q = x[:, 0]
        q[:, 2], q[:, 3] = mu, ls
        q[:, 4], q[:, 18], q[:, 19] = (p - pL) / sl, (pR - p) / sl, (pL - 2 * p + pR) / sl
        q[:, 20] = torch.where(hasl, (p - cl) / sc, torch.zeros_like(p))
        q[:, 21] = hasl.float()
    sd, cd, sh, ch = cond[:, 0], cond[:, 1], cond[:, 4], cond[:, 5]
    prod = torch.stack([sd * sh, sd * ch, cd * sh, cd * ch], -1)
    cond = torch.cat([cond, prod, torch.zeros(len(b), 8, device=cond.device)], -1)
    return x, role, mask, cond


# ---------------------------------------------------------------- boundary statistics phi


def phi_low(B, thr):
    """base (..., 3) -> 13 statistics. thr = (p99 |e_L|, p99.9 |e_L|, p99 |e_M|, p99.9 |e_M|)."""
    if torch.is_tensor(B):
        A = B.abs()
        ind = torch.stack([A[..., 0] > thr[0], A[..., 0] > thr[1], A[..., 1] > thr[2], A[..., 1] > thr[3]], -1).to(B.dtype)
        return torch.cat([B, A, B ** 2, ind], -1)
    A = np.abs(B)
    ind = np.stack([A[..., 0] > thr[0], A[..., 0] > thr[1], A[..., 1] > thr[2], A[..., 1] > thr[3]], -1).astype(np.float64)
    return np.concatenate([B, A, B ** 2, ind], -1)


class WModel:
    """log weight from phi: standardise, linear; cls: log w = logit; tilt: log w = theta.phi - log E_G0[exp]. Clipped."""

    def __init__(self, kind, mu, sd, coef, b0, thr, on, lo=-math.log(20), hi=math.log(20)):
        self.kind, self.mu, self.sd, self.coef, self.b0, self.thr, self.on = kind, mu, sd, coef, b0, thr, on
        self.lo, self.hi = lo, hi


    def logw_t(self, phi):
        if not self.on:
            return torch.zeros(phi.shape[:-1], dtype=phi.dtype, device=phi.device)
        T = lambda a: torch.as_tensor(a, dtype=phi.dtype, device=phi.device)
        return (((phi - T(self.mu)) / T(self.sd)) @ T(self.coef) + self.b0).clamp(self.lo, self.hi)
