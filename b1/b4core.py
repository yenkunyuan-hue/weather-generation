"""B4 (task 2026-12-11, round 4): lookahead weighting so that the month-block calm score is exact.

score s(m3) in {0..3} per 3 h segment (m3 = 3 h mean wind); S = sum s. Month block = 5 consecutive 6-d segments
(last block 6 segments, 12 blocks per 61-segment year). Block targets T_b from a block tree (B3-c calm-tree code,
unit = score, leaves = blocks). Lookahead models q_K (K = 144, 24, 12, 6): distribution of the final score Y of a
segment given its mean at level K and context. Weighted sampling p'(tok) ~ p_model(tok) P(block score = T_b | ..., tok),
block distribution = convolution of per-segment q distributions (log domain).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from b1.core import CALM

BSEG = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 61])
NBLK = 12
QK = (144, 24, 12, 6)
SU = 4                                   # score unit: 1/4 calm hour; a 3 h segment scores 0..12
SMAX3 = 3 * SU
QN = {144: 48 * SMAX3 + 1, 24: 8 * SMAX3 + 1, 12: 4 * SMAX3 + 1, 6: 2 * SMAX3 + 1}
NQF = 9
QFLOOR = 1e-6
NINF = float('-inf')


# ---------------------------------------------------------------- score
def pava_dec(y, w):
    """weighted isotonic (non-increasing) regression."""
    vals, wts, cnt = [], [], []
    for yi, wi in zip(y, w):
        vals.append(yi), wts.append(wi), cnt.append(1)
        while len(vals) > 1 and vals[-2] < vals[-1]:
            v2, w2, c2 = vals.pop(), wts.pop(), cnt.pop()
            v1, w1, c1 = vals.pop(), wts.pop(), cnt.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2)), wts.append(w1 + w2), cnt.append(c1 + c2)
    return np.concatenate([np.full(c, v) for v, c in zip(vals, cnt)])


def fit_score(v, width=0.05):
    """v: hourly train wind. -> dict with g(m) table and thresholds (t1 > t2 > t3) for the 4-level and the single version."""
    n = len(v) // 3 * 3
    X = v[:n].reshape(-1, 3)
    m, c = X.mean(1), (X < CALM).sum(1)
    edges = np.arange(0, m.max() + width, width)
    idx = np.clip(np.digitize(m, edges) - 1, 0, len(edges) - 1)
    cnt = np.bincount(idx, minlength=len(edges)).astype(float)
    sm = np.bincount(idx, weights=c, minlength=len(edges))
    ne = cnt > 0
    g = pava_dec(sm[ne] / cnt[ne], cnt[ne])
    lo = edges[ne]
    hi = np.r_[lo[1:], lo[-1] + width]

    def thr(level_of_g):
        s = level_of_g(g)
        t = []
        for k in (1, 2, 3):          # t_k = upper edge of the last bin with s >= k
            sel = np.nonzero(s >= k)[0]
            t.append(float(hi[sel[-1]]) if len(sel) else 0.)
        return t                     # [t1, t2, t3], t1 >= t2 >= t3
    return dict(edges=lo, g=g, nbins=int(ne.sum()), t4=thr(lambda x: np.floor(x + .5)),
                t1=thr(lambda x: np.where(x >= 1.5, 3, 0)))


def score_np(V3, t):
    return (V3 < t[0]).astype(np.int64) + (V3 < t[1]) + (V3 < t[2])


def score_t(V3, t):
    return (V3 < t[0]).long() + (V3 < t[1]).long() + (V3 < t[2]).long()


SEA_OF_MON = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 0])     # index = month (1..12)


def ctx3_np(t0, n3):
    """per 3 h segment of a sequence starting at t0 (00 UTC): season (0..3) * 8 + position in the day (0..7)."""
    ctr = np.datetime64(t0, 'h') + (3 * np.arange(n3) + 1).astype('timedelta64[h]')
    mon = ctr.astype('datetime64[M]').astype(np.int64) % 12 + 1
    return SEA_OF_MON[mon] * 8 + (3 * np.arange(n3) // 3) % 8


class Score:
    """g(m3 [, season, position]) = expected calm hours of a 3 h segment (isotonic non-increasing in m3, per context);
    score s = round(SU * g) in 0..SMAX3 (unit 1/4 calm hour)."""

    def __init__(self, v, t0, ctx_on, width=0.05):
        n3 = len(v) // 3
        X = v[:n3 * 3].reshape(-1, 3)
        m, c = X.mean(1), (X < CALM).sum(1)
        ctx = ctx3_np(t0, n3) if ctx_on else np.zeros(n3, np.int64)
        self.ctx_on = ctx_on
        self.edges = np.arange(0, m.max() + width, width)
        nb = len(self.edges)
        idx = np.clip(np.searchsorted(self.edges, m, side='right') - 1, 0, nb - 1)
        nctx = 32 if ctx_on else 1
        self.tab = np.zeros((nctx, nb))
        self.ncount = []
        for k in range(nctx):
            sel = ctx == k
            cnt = np.bincount(idx[sel], minlength=nb).astype(float)
            sm = np.bincount(idx[sel], weights=c[sel], minlength=nb)
            ne = np.nonzero(cnt > 0)[0]
            g = pava_dec(sm[ne] / cnt[ne], cnt[ne])
            full = np.zeros(nb)
            pos = np.searchsorted(ne, np.arange(nb), side='right') - 1     # step function: last non-empty bin at or below
            full = np.where(pos >= 0, g[np.clip(pos, 0, None)], g[0])
            self.tab[k] = full
            self.ncount.append(int(sel.sum()))
        self.delta = 0.
        self.stab = np.rint(SU * self.tab).astype(np.int64)
        self._t = {}

    def set_delta(self, delta):
        """rounding offset: s = floor(SU g + 1/2 + delta), clipped to 0..SMAX3."""
        self.delta = float(delta)
        self.stab = np.clip(np.floor(SU * self.tab + .5 + delta), 0, SMAX3).astype(np.int64)
        self._t = {}

    def calibrate(self, seqs, it=40):
        """single rounding offset so that the mean over seqs (calendar years) of sum s / (SU H) is 1 (bisection)."""
        def mean_ratio():
            r = []
            for q in seqs:
                nd = q['ndays']
                s = self.seq_s(q)[:nd * 8].sum()
                r.append(s / (SU * (q['v'][:nd * 24] < CALM).sum()))
            return float(np.mean(r))
        lo, hi = -.5, .5
        for _ in range(it):
            mid = (lo + hi) / 2
            self.set_delta(mid)
            if mean_ratio() > 1:
                hi = mid
            else:
                lo = mid
        best = min((lo, hi), key=lambda d: (self.set_delta(d), abs(mean_ratio() - 1))[1])
        self.set_delta(best)
        return best, mean_ratio()

    def ctx_np(self, t0, n3):
        return ctx3_np(t0, n3) if self.ctx_on else np.zeros(n3, np.int64)

    def _idx(self, V3):
        return np.clip(np.searchsorted(self.edges, V3, side='right') - 1, 0, len(self.edges) - 1)

    def g_np(self, V3, ctx):
        return self.tab[ctx, self._idx(V3)]

    def s_np(self, V3, ctx):
        return self.stab[ctx, self._idx(V3)]

    def seq_s(self, q):
        """scores of the 3 h segments of a sequence dict (V from q['h'][3])."""
        V3 = q['h'][3]['V']
        return self.s_np(V3, self.ctx_np(q['t0'], len(V3)))

    def s_t(self, V3, ctx):
        dev = V3.device
        if dev not in self._t:
            self._t[dev] = (torch.tensor(self.edges, dtype=torch.float32, device=dev), torch.tensor(self.stab, device=dev))
        e, st = self._t[dev]
        i = (torch.searchsorted(e, V3.float().contiguous(), right=True) - 1).clamp(0, len(self.edges) - 1)
        return st[ctx if self.ctx_on else torch.zeros_like(ctx), i]


# ---------------------------------------------------------------- blocks
def block_of(K, i):
    """block id of segment i of kind K (K in 144, 24, 12, 6, 3)."""
    return np.searchsorted(BSEG, (np.asarray(i) * K) // 144, side='right') - 1


def block_range(K, b):
    return BSEG[b] * 144 // K, BSEG[b + 1] * 144 // K


def block_scores(s3):
    """s3 (..., 61 * 48) -> (..., 12)."""
    cs = np.concatenate([np.zeros(s3.shape[:-1] + (1,)), np.cumsum(s3, -1)], -1)
    e = BSEG * 48
    return cs[..., e[1:]] - cs[..., e[:-1]]


# ---------------------------------------------------------------- lookahead q
def qfeat(K, v, l, r, doy, hod, m6, s6):
    hs = torch.zeros_like(v) if K >= 24 else torch.sin(hod)
    hc = torch.zeros_like(v) if K >= 24 else torch.cos(hod)
    return torch.stack([(v - 5) / 3, (l - 5) / 3, (r - 5) / 3, torch.sin(doy), torch.cos(doy), hs, hc,
                        (m6 - 5) / 3, s6 / 3], -1)


class QNet(nn.Module):
    """2-layer MLP, width 64. kind 'cat' (categorical) or 'bb' (beta-binomial, 6 d only)."""

    def __init__(self, K, kind='cat'):
        super().__init__()
        self.K, self.kind, self.n = K, kind, QN[K]
        self.net = nn.Sequential(nn.Linear(NQF, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(),
                                 nn.Linear(64, self.n if kind == 'cat' else 2))
        self.sigma = 0.

    def logp(self, x):
        o = self.net(x)
        if self.kind == 'cat':
            return torch.log_softmax(o, -1)
        a, b = F.softplus(o[..., 0]) + 1e-3, F.softplus(o[..., 1]) + 1e-3
        N = self.n - 1
        k = torch.arange(self.n, device=x.device, dtype=x.dtype)
        lc = torch.lgamma(torch.tensor(N + 1., device=x.device)) - torch.lgamma(k + 1) - torch.lgamma(N - k + 1)
        a, b = a[..., None], b[..., None]
        return lc + torch.lgamma(k + a) + torch.lgamma(N - k + b) - torch.lgamma(N + a + b) \
            - (torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b))

    def dist(self, x):
        """floored log distribution (float64)."""
        lp = self.logp(x.float()).double()
        lp = torch.logaddexp(lp, torch.full_like(lp, math.log(QFLOOR)))
        return lp - torch.logsumexp(lp, -1, keepdim=True)


# ---------------------------------------------------------------- log-domain convolution
def lconv(a, b):
    """a (..., n), b (..., m) log pmfs -> (..., n + m - 1)."""
    n, m = a.shape[-1], b.shape[-1]
    if m > n:
        a, b, n, m = b, a, m, n
    out = None
    for j in range(m):
        t = F.pad(a, (j, m - 1 - j), value=NINF) + b[..., j:j + 1]
        out = t if out is None else torch.logaddexp(out, t)
    return out


def ldelta(shape, dev, val=0):
    x = torch.full(shape + (val + 1,), NINF, dtype=torch.float64, device=dev)
    x[..., val] = 0.
    return x


def lgauss(sig, dev):
    if sig <= 0:
        return None
    w = int(math.ceil(4 * sig))
    k = torch.arange(-w, w + 1, device=dev, dtype=torch.float64)
    lp = -.5 * (k / sig) ** 2
    return lp - torch.logsumexp(lp, 0), w


def lgather(R, idx):
    """R (B, L) log pmf, idx (B, ...) long -> R[idx] with -inf outside [0, L)."""
    B, L = R.shape
    sh = idx.shape
    flat = idx.reshape(B, -1)
    ok = (flat >= 0) & (flat < L)
    g = torch.gather(R, 1, flat.clamp(0, L - 1))
    return torch.where(ok, g, torch.full_like(g, NINF)).reshape(sh)


def ltrunc(x, n):
    """keep the first n entries (sums above the target are irrelevant)."""
    return x[..., :n] if x.shape[-1] > n else x


# ---------------------------------------------------------------- per-level arrays (numpy, synthetic or real years)
PARENT = {144: None, 24: 144, 12: 24, 6: 12}
GROUP = {144: 10 ** 6, 24: 6, 12: 2, 6: 2}       # segments generated together (right neighbour known within a group)


def right_np(V, K):
    """right-neighbour rule: same level inside the group generated together, else the parent-level value."""
    n = len(V[K])
    k = np.arange(n)
    r = V[K].copy()
    nxt = k + 1 < n
    same = nxt & ((k + 1) % GROUP[K] != 0)
    r[same] = V[K][k[same] + 1]
    if PARENT[K] is not None:
        Kp = PARENT[K]
        oth = nxt & ~same
        r[oth] = V[Kp][(k[oth] + 1) * K // Kp]
    return r


def level_np(V, q, K, sc):
    """V: dict K -> means (one year); q: the calendar-year sequence (time, given). -> features (n, 9), Y (n,), pos, month."""
    v = V[K]
    n = len(v)
    l = np.r_[v[:1], v[:-1]]
    r = right_np(V, K)
    ctr = np.arange(n) * K + K // 2
    doy = q['doya'][ctr]
    hod = 2 * np.pi * (ctr % 24) / 24
    seg = np.arange(n) * K // 144
    m6, s6 = V[144][seg], q['given'][seg, 0]
    s3 = sc.s_np(V[3], sc.ctx_np(q['t0'], len(V[3])))
    Y = s3.reshape(n, -1).sum(1)
    hs = np.zeros(n) if K >= 24 else np.sin(hod)
    hc = np.zeros(n) if K >= 24 else np.cos(hod)
    X = np.stack([(v - 5) / 3, (l - 5) / 3, (r - 5) / 3, np.sin(doy), np.cos(doy), hs, hc, (m6 - 5) / 3, s6 / 3], -1)
    pos = (ctr % 24) // K if K < 24 else np.zeros(n, np.int64)
    mon = (q['t0'] + ctr.astype('timedelta64[h]')).astype('datetime64[M]').astype(np.int64) % 12 + 1
    return X, Y, pos, mon


def season_of(mon):
    return {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}[int(mon)]
