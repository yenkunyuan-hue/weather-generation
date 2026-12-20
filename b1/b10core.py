"""B10 coordinates: within a day, low 3 h segments carry their deficit d = u - v (> 0), high ones their excess e = v - u (>= 0).

Section 1 (u = CALM):  net = 8 (m_d - u) = E - D;  D in (D_lo, D_hi), D_lo = max(0, -net), D_hi = (u - v_min) n_L, v_min = 0 (so DM = u).
3.1 (cell design): day token t = (D - D_lo) / (D_hi - D_lo) (only for 0 < n_L < 8); then, in time order,
    low:  lo = max(eps, R_D - DM * r), hi = min(DM, R_D - eps * r)   (r = lows left after this one), q = (d - lo) / (hi - lo)
    high: q = e / R_E;  the last low / last high of the day is not drawn (takes the remainder).
3.4 (piece design): pieces = maximal same-state runs inside the day (length l_k);
    low piece:  lo = max(eps l_k, R_D - DM * Lr), hi = min(DM l_k, R_D - eps * Lr) (Lr = segments in the later low pieces), token
                (D_k - lo) / (hi - lo);  high piece: E_k / R_E;  last low / high piece not drawn;
    then inside each piece the cell scheme with the piece total and the lows / highs left inside the piece.
All functions are plain numpy on one day (8 values) so they serve the checks, the training data and (vectorised elsewhere) sampling.
"""
import json

import numpy as np

from b1.core import CALM
from b1.prep import OUT

U = CALM
EPS = 1e-3
NB = 32


def site10():
    return json.load(open(f'{OUT}/b10_site.json'))


def make_site(tr):
    # v_min = 0 (decision 2026-12-13, option (a)): any day mean >= 0 has a feasible n_L. Old: 0.9 x training min of 3 h means.
    vmin = 0.
    d = dict(u=U, vmin=vmin, DM=U - vmin, eps=EPS)
    json.dump(d, open(f'{OUT}/b10_site.json', 'w'), indent=1)
    return d


def day_bounds(net, nL, DM):
    """(D_lo, D_hi) for 0 < nL < 8; fixed D for nL in (0, 8). Returns (lo, hi, feasible)."""
    if nL == 0:
        return 0., 0., net >= 0
    if nL == 8:
        return -net, -net, (0 < -net <= DM * 8)
    lo, hi = max(0., -net), DM * nL
    return lo, hi, lo < hi


def low_bounds(R, r, DM, eps=EPS, l=1):
    return max(eps * l, R - DM * r), min(DM * l, R - eps * r)


def encode_day(v, DM):
    """v (8,) -> dict with c, nL, net, D, E, Dlo, Dhi, t (nan if none), q (8,) cell tokens (nan if not drawn), feasible flag."""
    c = (v < U).astype(int)
    nL = int(c.sum())
    m = v.mean()
    net = 8 * (m - U)
    d = np.where(c == 1, U - v, 0.)
    e = np.where(c == 0, v - U, 0.)
    D, E = d.sum(), e.sum()
    lo, hi, ok = day_bounds(net, nL, DM)
    t = (D - lo) / (hi - lo) if 0 < nL < 8 else np.nan
    q = np.full(8, np.nan)
    RD, RE = D, E
    lowsleft, highsleft = nL, 8 - nL
    for j in range(8):
        if c[j]:
            lowsleft -= 1
            if lowsleft > 0:
                a, b = low_bounds(RD, lowsleft, DM)
                ok &= a <= d[j] + 1e-9 and d[j] <= b + 1e-9 and b > a
                q[j] = (d[j] - a) / (b - a) if b > a else 0.5
            RD -= d[j]
        else:
            highsleft -= 1
            if highsleft > 0:
                q[j] = e[j] / RE if RE > 0 else 0.
            RE -= e[j]
    return dict(c=c, nL=nL, m=m, net=net, D=D, E=E, Dlo=lo, Dhi=hi, t=t, q=q, ok=bool(ok))


def decode_day(m, c, t, q, DM):
    """inverse of encode_day: m (day mean), c (8,), t (scalar or nan), q (8,) -> v (8,), feasible flag."""
    nL = int(c.sum())
    net = 8 * (m - U)
    lo, hi, ok = day_bounds(net, nL, DM)
    D = lo + t * (hi - lo) if 0 < nL < 8 else lo
    E = net + D
    v = np.zeros(8)
    RD, RE = D, E
    lowsleft, highsleft = nL, 8 - nL
    for j in range(8):
        if c[j]:
            lowsleft -= 1
            if lowsleft > 0:
                a, b = low_bounds(RD, lowsleft, DM)
                ok &= b > a
                dj = a + q[j] * (b - a)
            else:
                dj = RD
            ok &= EPS - 1e-9 <= dj <= DM + 1e-9
            v[j] = U - dj
            RD -= dj
        else:
            highsleft -= 1
            ej = q[j] * RE if highsleft > 0 else RE
            ok &= ej >= -1e-9
            v[j] = U + ej
            RE -= ej
    return v, bool(ok)


def pieces(c):
    """list of (start, length, state) of maximal same-state runs inside the day."""
    out, s = [], 0
    for j in range(1, 9):
        if j == 8 or c[j] != c[s]:
            out.append((s, j - s, int(c[s])))
            s = j
    return out


def encode_day_seg(v, DM):
    """piece design: returns dict t, P (piece tokens, list aligned with pieces, nan if not drawn), q (8,) within-piece tokens."""
    base = encode_day(v, DM)
    c = base['c']
    pcs = pieces(c)
    d = np.where(c == 1, U - v, 0.)
    e = np.where(c == 0, v - U, 0.)
    RD, RE = base['D'], base['E']
    ok = base['ok']
    P = np.full(len(pcs), np.nan)
    tot = []
    lowlen = [l for (_, l, s) in pcs if s == 1]
    highn = sum(1 for p in pcs if p[2] == 0)
    li = 0
    hi_seen = 0
    for k, (s, l, st) in enumerate(pcs):
        if st == 1:
            Dk = d[s:s + l].sum()
            Lr = sum(lowlen[li + 1:])
            if li < len(lowlen) - 1:
                a, b = low_bounds(RD, Lr, DM, l=l)
                ok &= b > a and a - 1e-9 <= Dk <= b + 1e-9
                P[k] = (Dk - a) / (b - a) if b > a else 0.5
            li += 1
            RD -= Dk
            tot.append(Dk)
        else:
            Ek = e[s:s + l].sum()
            hi_seen += 1
            if hi_seen < highn:
                P[k] = Ek / RE if RE > 0 else 0.
            RE -= Ek
            tot.append(Ek)
    q = np.full(8, np.nan)
    for (s, l, st), T in zip(pcs, tot):
        R = T
        for j in range(s, s + l):
            left = s + l - j - 1
            if left == 0:
                break
            if st == 1:
                a, b = low_bounds(R, left, DM)
                ok &= b > a
                q[j] = (d[j] - a) / (b - a) if b > a else 0.5
                R -= d[j]
            else:
                q[j] = e[j] / R if R > 0 else 0.
                R -= e[j]
    return dict(base, pcs=pcs, P=P, qs=q, ok=bool(ok))


def decode_day_seg(m, c, t, P, q, DM):
    nL = int(c.sum())
    net = 8 * (m - U)
    lo, hi, ok = day_bounds(net, nL, DM)
    D = lo + t * (hi - lo) if 0 < nL < 8 else lo
    E = net + D
    pcs = pieces(c)
    lowlen = [l for (_, l, s) in pcs if s == 1]
    highn = sum(1 for p in pcs if p[2] == 0)
    RD, RE = D, E
    li = hs = 0
    v = np.zeros(8)
    for k, (s, l, st) in enumerate(pcs):
        if st == 1:
            Lr = sum(lowlen[li + 1:])
            if li < len(lowlen) - 1:
                a, b = low_bounds(RD, Lr, DM, l=l)
                ok &= b > a
                T = a + P[k] * (b - a)
            else:
                T = RD
            li += 1
            RD -= T
        else:
            hs += 1
            T = P[k] * RE if hs < highn else RE
            RE -= T
        R = T
        for j in range(s, s + l):
            left = s + l - j - 1
            if st == 1:
                if left:
                    a, b = low_bounds(R, left, DM)
                    ok &= b > a
                    x = a + q[j] * (b - a)
                else:
                    x = R
                ok &= EPS - 1e-9 <= x <= DM + 1e-9
                v[j] = U - x
            else:
                x = q[j] * R if left else R
                ok &= x >= -1e-9
                v[j] = U + x
            R -= x
    return v, bool(ok)


class QB2:
    """the existing lower-token binning (Bins2: 32 coarse quantile bins x 32 fine quantile bins, value = fine-bin midpoint)."""

    def __init__(self, x):
        from b1.b2core import Bins2
        x = np.asarray(x, float)
        self.b = Bins2(np.clip(x[np.isfinite(x)], 0., 1.))     # 9 real low segments sit at 4.47 - 2e-7 (float32): q slightly < 0

    def cf(self, x):
        c = self.b.coarse(x)
        return c, self.b.fine(x, c)

    def quant(self, x):
        x = np.asarray(x, float)
        out = np.full_like(x, np.nan)
        f = np.isfinite(x)
        if f.any():
            c, fi = self.cf(np.clip(x[f], 0., 1.))
            out[f] = self.b.mid(c, fi)
        return out


class QBins:
    """32 quantile bins on [0, 1]; value of a bin = median of the training values in it."""

    def __init__(self, x, nb=NB):
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        self.edges = np.quantile(x, np.linspace(0, 1, nb + 1))
        self.edges[0], self.edges[-1] = 0., 1.
        idx = self.idx(x)
        self.mid = np.array([np.median(x[idx == k]) if (idx == k).any() else .5 * (self.edges[k] + self.edges[k + 1]) for k in range(nb)])

    def idx(self, x):
        return np.clip(np.searchsorted(self.edges, x, side='right') - 1, 0, len(self.edges) - 2)

    def quant(self, x):
        x = np.asarray(x, float)
        out = np.full_like(x, np.nan)
        f = np.isfinite(x)
        out[f] = self.mid[self.idx(x[f])]
        return out
