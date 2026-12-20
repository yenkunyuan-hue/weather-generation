"""Diurnal base model M (small MLP) of the three wind splits 1 d -> 12 h -> 6 h -> 3 h.
y = logit(f), f = left child mean / (2 parent mean) clipped [1e-3, 1 - 1e-3];  y | x ~ N(mu, sigma^2), mu = logit(f_base) + M_0(x),
log sigma = log sigma0[level] + M_1(x). The W tokens are z = (y - mu) / sigma. Fixed weights: b1/out/b6_M_v3.pt."""

import numpy as np
import torch
import torch.nn as nn

from b1.b3core import FB_LO, FB_HI

LEVELS = (24, 12, 6)                 # parent kinds of the three splits
SLOT0 = {24: 0, 12: 1, 6: 3}         # slot one-hot offset: 1 + 2 + 4 = 7
import os
MV = int(os.environ.get('B6_MV', 1))        # 2: + slot one-hot x doy sin/cos (1st, 2nd) products (28)
NF = 3 + 7 + 4 + 4 + 3 + (28 if MV >= 2 else 0)     # 3: + those 28 also linear (skip) into mu / log sigma
torch.set_num_threads(8)


def logit(x):
    return np.log(x / (1 - x))


def nbrs(Vp):
    return np.r_[Vp[:1], Vp[:-1]], np.r_[Vp[1:], Vp[-1:]]


def fbase(Vp):
    pL, pR = nbrs(Vp)
    ok = Vp > 0
    return np.where(ok, .5 - (pR - pL) / (16 * np.where(ok, Vp, 1)), .5).clip(FB_LO, FB_HI)


def feats(K, Vp, V24, t0, st):
    """features of every split at parent level K (parent series Vp, real/reconstructed daily means V24)."""
    n = len(Vp)
    per = 24 // K
    i = np.arange(n)
    day = i // per
    st0 = t0 + (i * K).astype('timedelta64[h]')
    yr = st0.astype('datetime64[Y]')
    doy = (st0 + np.timedelta64(K // 2, 'h') - yr.astype('datetime64[h]')).astype(np.float64) / (24 * 365.25)
    a = 2 * np.pi * doy
    nd = len(V24) // 6 * 6
    m6 = np.repeat(V24[:nd].reshape(-1, 6).mean(1), 6)
    s6 = np.repeat(V24[:nd].reshape(-1, 6).std(1), 6)
    m6, s6 = np.r_[m6, np.full(len(V24) - nd, m6[-1])], np.r_[s6, np.full(len(V24) - nd, s6[-1])]
    pL, pR = nbrs(Vp)
    sl = st['sig_l'][str(K)]
    X = np.zeros((n, NF))
    X[:, LEVELS.index(K)] = 1
    X[i, 3 + SLOT0[K] + i % per] = 1
    X[:, 10:14] = np.stack([np.sin(a), np.cos(a), np.sin(2 * a), np.cos(2 * a)], 1)
    X[:, 14] = Vp / st['v_mean']
    X[:, 15] = V24[day] / st['v_mean']
    X[:, 16] = m6[day] / st['v_mean']
    X[:, 17] = s6[day] / st['d_std']
    X[:, 18:21] = np.stack([(Vp - pL) / sl, (pR - Vp) / sl, (pL - 2 * Vp + pR) / sl], 1)
    if MV >= 2:
        X[:, 21:49] = (X[:, 3:10, None] * X[:, None, 10:14]).reshape(n, 28)
    mon = st0.astype('datetime64[M]').astype(np.int64) % 12
    hour = (st0.astype(np.int64) % 24)
    return X, logit(fbase(Vp)), mon, hour, SLOT0[K] + i % per


class M(nn.Module):
    def __init__(self, ls0, w=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(NF, w), nn.GELU(), nn.Linear(w, w), nn.GELU(), nn.Linear(w, 2))
        nn.init.zeros_(self.net[-1].weight), nn.init.zeros_(self.net[-1].bias)
        self.register_buffer('ls0', torch.tensor(ls0, dtype=torch.float32))
        if MV == 3:
            self.skip = nn.Linear(28, 2)
            nn.init.zeros_(self.skip.weight), nn.init.zeros_(self.skip.bias)

    def forward(self, X, lb):
        o = self.net(X)
        if hasattr(self, 'skip'):
            o = o + self.skip(X[:, 21:49])
        return lb + o[:, 0], self.ls0[X[:, :3].argmax(1)] + o[:, 1]
