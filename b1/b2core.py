"""Two-step token bins (32 coarse x 32 fine, quantiles of the training years; decoded to the middle of the fine bin), the 6-h amplitude, and the
daily-mean coordinates stored in the data files."""
import math

import numpy as np
import torch

from b1.core import NB, SPL, children

E1 = np.array([1., -1., 0.]) / np.sqrt(2)
E2 = np.array([1., 1., -2.]) / np.sqrt(6)
TYPES = ['T0', 'T1', 'T2', 'T3', 'T4', 'K1', 'K2a', 'K2b', 'W3', 'K3', 'W4', 'K4', 'W5', 'K5', 'A6']
TI = {t: n for n, t in enumerate(TYPES)}
A6_EPS = 1e-3


# ---------------------------------------------------------------- budget maths (numpy)
def budget_tokens(days, m6):
    u = days - m6[:, None]
    SS = (u ** 2).sum(1)
    h = u[:, :3].mean(1)
    r = np.sign(h) * np.sqrt(np.clip(6 * h ** 2 / np.where(SS > 0, SS, 1), 0, 1))
    wl, wr = u[:, :3] - h[:, None], u[:, 3:] + h[:, None]
    WL, WR = (wl ** 2).sum(1), (wr ** 2).sum(1)
    rem = WL + WR
    eta = np.where(rem > 1e-12, WL / np.where(rem > 1e-12, rem, 1), .5)
    thL = np.arctan2(wl @ E2, wl @ E1) % (2 * np.pi)
    thR = np.arctan2(wr @ E2, wr @ E1) % (2 * np.pi)
    return SS, np.stack([r, eta, thL, thR], 1)


def pair_R(days12, m6a, m6b):
    m12 = (m6a + m6b) / 2
    s12 = days12.std(-1)
    return 12 * s12 ** 2 - 6 * (m6a - m12) ** 2 - 6 * (m6b - m12) ** 2, s12


def a6_of(v, V3):
    r = np.repeat(V3, 3)[:len(v)]
    d = np.where(r > 0, v / np.where(r > 0, r, 1) - 1, 0.)
    return np.sqrt((d.reshape(-1, 6) ** 2).mean(1))


def b2_real(q, variant):
    """adds q['b2']: budget tokens (n6, 5) [kappa, r, eta, thL, thR], SS, R, s12, validity, A6."""
    H = q['H']
    n6 = H // 144
    days = q['h'][24]['V'].reshape(n6, 6)
    m6 = q['h'][144]['V']
    SS, T = budget_tokens(days, m6)
    tok = np.zeros((n6, 5))
    tok[:, 1:] = T
    R, s12 = 6 * (days.std(1) ** 2) * 0 + SS, np.full(n6, np.nan)
    ok0 = np.zeros(n6, bool)
    if variant == 'B':
        for p in range(n6 // 2):
            a = 2 * p
            Rp, s = pair_R(days[a:a + 2].reshape(-1), m6[a], m6[a + 1])
            R[a] = R[a + 1] = Rp
            s12[a] = s12[a + 1] = s
            ok0[a] = Rp > 1e-9
            tok[a, 0] = SS[a] / Rp if Rp > 1e-9 else .5
    okT = SS > 1e-9
    q['b2'] = dict(tok=tok, SS=SS, R=R, s12=s12, ok0=ok0, okT=okT, A6=a6_of(q['v'], q['h'][3]['V']))


# ---------------------------------------------------------------- two-step bins
class Bins2:
    def __init__(self, x):
        x = np.sort(x)
        self.e = np.quantile(x, np.linspace(0, 1, NB + 1))
        self.fe = np.zeros((NB, NB + 1))
        c = self.coarse(x)
        for k in range(NB):
            xs = x[c == k]
            self.fe[k] = np.quantile(xs, np.linspace(0, 1, NB + 1)) if len(xs) else np.full(NB + 1, self.e[k])

    def coarse(self, x):
        return np.clip(np.searchsorted(self.e[1:-1], x, side='right'), 0, NB - 1)

    def fine(self, x, c):
        out = np.zeros(len(x), np.int64)
        for k in np.unique(c):
            m = c == k
            out[m] = np.clip(np.searchsorted(self.fe[k][1:-1], x[m], side='right'), 0, NB - 1)
        return out

    def mid(self, c, f):
        return (self.fe[c, f] + self.fe[c, f + 1]) / 2


# ---------------------------------------------------------------- torch state
class TState2:
    """round-1 TState plus budget tokens, SS / R / s12 (raw), wind shares of L3-L5, A6."""

    def __init__(self, base, seqs, dev, real=True):
        self.__dict__.update(base.__dict__)
        n6 = self.given.shape[1]
        P = lambda arrs, n: torch.tensor(np.stack([np.pad(a, [(0, n - len(a))] + [(0, 0)] * (a.ndim - 1)) for a in arrs]),
                                         dtype=torch.float32, device=dev)
        b2 = [q['b2'] for q in seqs]
        self.tok = P([b['tok'] for b in b2], n6) if real else torch.zeros(self.B, n6, 5, device=dev)
        self.SS = P([b['SS'] for b in b2], n6) if real else torch.zeros(self.B, n6, device=dev)
        self.R = P([np.nan_to_num(b['R']) for b in b2], n6)
        self.s12 = P([np.nan_to_num(b['s12']) for b in b2], n6)
        self.s6raw = P([q['given'][:, 0] for q in seqs], n6)
        n6h = self.hk[6].shape[1]
        self.A6 = P([b['A6'] for b in b2], n6h) if real else torch.zeros(self.B, n6h, device=dev)
        self.fw = {}
        for s in (3, 4, 5):
            n = self.hk[SPL[s][1]].shape[1]
            self.fw[s] = P([q['f'][s]['fw'] for q in seqs], n) if real else torch.zeros(self.B, n, device=dev)


def pstart(kp, i):
    return 72 * i + 24 if kp == 48 else 3 * i + 1 if kp == 2 else kp * i


def _seg2(X, ctr, tc, K):
    V, E, Ecs, dw, dk = X.unbind(-1)
    k = torch.where(Ecs > 0, E / Ecs.clamp_min(1e-6), torch.zeros_like(E))
    off = ctr - tc
    z = torch.zeros_like(V)
    return torch.stack([(V - 5.0) / 3.0, k, 4 * dw, 4 * dk, (Ecs > 0).float(), off / 144, (off / K).clamp(-6, 6),
                        z + math.log2(K) / 8], -1)


def derived_fw(ts, s, b, i):
    """wind share of split s at parent i from the current wind values."""
    kp, w = SPL[s][1], SPL[s][4]
    (ka, ia), _ = children(s, i)
    Vp = ts.hk[kp][b, i, 0]
    return torch.where(Vp > 0, w * ts.hk[ka][b, ia, 0] / Vp.clamp_min(1e-6), torch.full_like(Vp, w))
