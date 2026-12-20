"""B2 (task 2026-12-11, round 2): budget coordinates for 6 d -> 1 d wind (exact std), two-step bins, upward task, A6 token.

Budget (one 6-d segment, daily means x_1..x_6, mean m6, u = x - m6, SS = sum u^2):
  T1 r = sign(h) sqrt(6 h^2 / SS), h = mean(u_1..3);  T2 eta = W_L / (SS - 6 h^2);  T3 theta_L, T4 theta_R (3-day shapes on e1, e2)
  B: pairs of segments (2p, 2p+1), T0 kappa = SS_1 / R, R = 12 s12^2 - 6 (m6_1 - m12)^2 - 6 (m6_2 - m12)^2. A last unpaired segment
  uses SS = 6 s6^2 (as A).
Two-step bins: coarse 32 (train quantiles) and fine 32 inside each coarse bin (train quantiles); decode = fine-bin midpoint.
One trunk; coarse head, and a fine head that reads the coarse bin (embedding).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from b1.core import CANON, KINDS, KI, LEVEL_OF, NB, SPL, ARBlock, children, n_of

E1 = np.array([1., -1., 0.]) / np.sqrt(2)
E2 = np.array([1., 1., -2.]) / np.sqrt(6)
TYPES = ['T0', 'T1', 'T2', 'T3', 'T4', 'K1', 'K2a', 'K2b', 'W3', 'K3', 'W4', 'K4', 'W5', 'K5', 'A6']
TI = {t: n for n, t in enumerate(TYPES)}
SPLIT_OF = {'K1': (0, 1), 'K2a': (1, 1), 'K2b': (2, 1), 'W3': (3, 0), 'K3': (3, 1), 'W4': (4, 0), 'K4': (4, 1),
            'W5': (5, 0), 'K5': (5, 1)}
BUD = ['T0', 'T1', 'T2', 'T3', 'T4']
UP = ['T0', 'T1', 'T2', 'T3', 'T4', 'W3', 'W4', 'W5']
FEAT2, NQ, ROLES2 = 32, 28, 11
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


def budget_days(m6, SS, T):
    r, eta, thL, thR = T[:, 0], T[:, 1], T[:, 2], T[:, 3]
    h = r * np.sqrt(SS / 6)
    rem = SS * (1 - r ** 2)
    wl = np.sqrt(eta * rem)[:, None] * (np.cos(thL)[:, None] * E1 + np.sin(thL)[:, None] * E2)
    wr = np.sqrt((1 - eta) * rem)[:, None] * (np.cos(thR)[:, None] * E1 + np.sin(thR)[:, None] * E2)
    return np.concatenate([m6[:, None] + h[:, None] + wl, m6[:, None] - h[:, None] + wr], 1)


def t_budget_days(m6, SS, T):
    """torch version: m6, SS (B,), T (B, 4) -> (B, 6)."""
    e1, e2 = (torch.tensor(e, dtype=T.dtype, device=T.device) for e in (E1, E2))
    r, eta, thL, thR = T.unbind(-1)
    h = r * (SS / 6).clamp_min(0).sqrt()
    rem = (SS * (1 - r ** 2)).clamp_min(0)
    wl = (eta * rem).sqrt()[:, None] * (torch.cos(thL)[:, None] * e1 + torch.sin(thL)[:, None] * e2)
    wr = ((1 - eta) * rem).sqrt()[:, None] * (torch.cos(thR)[:, None] * e1 + torch.sin(thR)[:, None] * e2)
    return torch.cat([m6[:, None] + h[:, None] + wl, m6[:, None] - h[:, None] + wr], 1)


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


def token_values(q, typ):
    """real values and validity of one token type for one sequence (index = its own parent / segment index)."""
    if typ in BUD:
        b = q['b2']
        n = TI[typ]
        return b['tok'][:, n], (b['ok0'] if typ == 'T0' else b['okT'])
    if typ == 'A6':
        A = q['b2']['A6']
        return A, np.ones(len(A), bool)
    s, var = SPLIT_OF[typ]
    f = q['f'][s]
    return (f['fw'], f['w_ok']) if var == 0 else (f['fk'], f['k_ok'])


def fit_bins2(seqs, variant):
    bins = {}
    for typ in TYPES:
        if typ == 'T0' and variant == 'A':
            continue
        x = np.concatenate([token_values(q, typ)[0][token_values(q, typ)[1]] for q in seqs])
        bins[typ] = Bins2(x)
    return bins


def a6_stats(seqs):
    la = np.log(np.concatenate([q['b2']['A6'] for q in seqs]) + A6_EPS)
    return float(la.mean()), float(la.std())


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


def geom(typ, i):
    """-> kp, ca, ia, coarse kinds, level (for the e features)."""
    if typ in BUD:
        return 144, 24, 6 * i, [144], 1
    if typ == 'A6':
        return 6, 3, 2 * i, [K for K in CANON if K > 3], 5
    s, var = SPLIT_OF[typ]
    kp = SPL[s][1]
    (ka, ia), _ = children(s, i)
    return kp, ka, ia, [K for K in CANON if K > ka], LEVEL_OF[s]


def edge_feats(ts, b, kids):
    """kids: list of (kind, idx tensor). -> mults (Q, 2 len(kids)) (finest 3 h edge / child mean - 1), neighbour edges."""
    V3 = ts.hk[3][..., 0]
    n3 = ts.hk[3].shape[1]
    out = []
    for K, n in kids:
        f3, l3 = n * (K // 3), (n + 1) * (K // 3) - 1
        Vk = ts.hk[K][b, n, 0]
        for e in (f3, l3):
            out.append(torch.where(Vk > 0, V3[b, e.clamp(0, n3 - 1)] / Vk.clamp_min(1e-6) - 1, torch.zeros_like(Vk)))
    K0, n0 = kids[0]
    K1, n1 = kids[-1]
    le, re = n0 * (K0 // 3) - 1, (n1 + 1) * (K1 // 3)
    okl, okr = (le >= 0).float(), (re < (ts.nh[b] // 3)).float()
    nb = [(V3[b, le.clamp(0, n3 - 1)] - 5) / 3 * okl, (V3[b, re.clamp(0, n3 - 1)] - 5) / 3 * okr, okl, okr]
    return torch.stack(out, -1), torch.stack(nb, -1)


def qfeat(ts, typ, b, i, up, a6mu=0., a6sd=1.):
    """query features (Q, NQ)."""
    Q, dev = len(b), ts.dev
    qf = torch.zeros(Q, NQ, device=dev)
    qf[:, 0] = float(up)
    kp, ca, ia, coarse, lvl = geom(typ, i)
    qf[:, 27] = lvl / 6
    if typ in BUD:
        j = i
        if up:
            kids = [(24, 6 * j + d) for d in range(6)]
            m, nb = edge_feats(ts, b, kids)
            qf[:, 1:13], qf[:, 13:17] = 3 * m, nb
        n = TI[typ]
        T = ts.tok[b, j]
        vals = torch.stack([T[:, 0], T[:, 1], T[:, 2], torch.sin(T[:, 3]), torch.cos(T[:, 3]), torch.sin(T[:, 4]),
                            torch.cos(T[:, 4])], -1)
        known = torch.tensor([0, 1, 2, 3, 3, 4, 4], device=dev) < n
        qf[:, 17:24] = vals * known
        if typ == 'T0':
            qf[:, 25] = ts.R[b, j].clamp_min(0).div(12).sqrt() / 3
            jn = (j + 1).clamp(max=ts.hk[144].shape[1] - 1)
            qf[:, 26] = (ts.hk[144][b, jn, 0] - ts.hk[144][b, j, 0]) / 3
        else:
            qf[:, 25] = ts.SS[b, j].clamp_min(0).div(6).sqrt() / 3
        return qf
    if typ == 'A6':
        qf[:, 17] = (ts.hk[3][b, 2 * i, 0] - 5) / 3
        qf[:, 18] = (ts.hk[3][b, 2 * i + 1, 0] - 5) / 3
        for d in range(1, 5):
            jj = i - d
            ok = (jj >= 0).float()
            qf[:, 18 + d] = (torch.log(ts.A6[b, jj.clamp(min=0)] + A6_EPS) - a6mu) / a6sd * ok
        return qf
    s, var = SPLIT_OF[typ]
    (ka, ia_), (kb, ib) = children(s, i)
    qf[:, 24] = SPL[s][4]
    if up:
        m, nb = edge_feats(ts, b, [(ka, ia_), (kb, ib)])
        qf[:, 1:5], qf[:, 13:17] = 3 * m, nb
    if var == 1:
        P = ts.hk[kp][b, i]
        A, Bc = ts.hk[ka][b, ia_], ts.hk[kb][b, ib]
        qf[:, 17] = torch.where(P[:, 2] > 0, A[:, 2] / P[:, 2].clamp_min(1e-6), torch.zeros_like(P[:, 2]))
        qf[:, 18] = derived_fw(ts, s, b, i)
        qf[:, 19], qf[:, 20] = (A[:, 2] > 0).float(), (Bc[:, 2] > 0).float()
        qf[:, 21] = 1.
    return qf


def derived_fw(ts, s, b, i):
    """wind share of split s at parent i from the current wind values."""
    kp, w = SPL[s][1], SPL[s][4]
    (ka, ia), _ = children(s, i)
    Vp = ts.hk[kp][b, i, 0]
    return torch.where(Vp > 0, w * ts.hk[ka][b, ia, 0] / Vp.clamp_min(1e-6), torch.full_like(Vp, w))


def build2(ts, typ, b, i, up, drop=None, a6=(0., 1.)):
    kp, ca, ia, coarse, lvl = geom(typ, i)
    Q, dev = len(b), ts.dev
    plen = 48 if kp == 48 else 2 if kp == 2 else kp
    tc = pstart(kp, i).float() + plen / 2
    tci = tc.long().clamp(max=ts.doya.shape[1] - 1)
    toks, masks = [None], [torch.zeros(Q, dtype=torch.bool, device=dev)]
    toks.append(_seg2(ts.hk[kp][b, i], tc, tc, plen)), masks.append(torch.zeros(Q, dtype=torch.bool, device=dev))
    for K in CANON:
        for d in (-2, -1, 0, 1, 2):
            j = torch.div(tc, K, rounding_mode='floor').long() + d
            ok = (j >= 0) & ((j + 1) * K <= ts.nh[b]) & torch.tensor(K in coarse, device=dev)
            jj = j.clamp(0, ts.hk[K].shape[1] - 1)
            toks.append(_seg2(ts.hk[K][b, jj], jj.float() * K + K / 2, tc, K)), masks.append(~ok)
    nlev = ts.nh[b] // ca
    for d in (1, 2, 3, 4):
        j = ia - d
        jj = j.clamp(min=0)
        toks.append(_seg2(ts.hk[ca][b, jj], jj.float() * ca + ca / 2, tc, ca)), masks.append(j < 0)
    j6 = torch.div(tc, 144, rounding_mode='floor').long().clamp(max=ts.given.shape[1] - 1)
    n6 = torch.div(ts.nh[b], 144, rounding_mode='floor')
    gs = []
    for d in (-1, 0, 1):
        j = j6 + d
        ok = ((j >= 0) & (j < n6)).float()[:, None]
        gs.append(ts.given[b, j.clamp(0, ts.given.shape[1] - 1)] * ok)
    dg = drop if drop is not None else torch.zeros(Q, 3, device=dev)
    gfe = torch.cat([torch.cat(gs, -1) * (1 - dg[:, 1:2]), ts.knob[b, j6] * (1 - dg[:, 0:1]), dg[:, :2],
                     (ts.s12[b, j6] / 3)[:, None] * (1 - dg[:, 1:2])], -1)
    toks.append(gfe), masks.append(torch.zeros(Q, dtype=torch.bool, device=dev))
    # right neighbours (upward task only): child-level segments after the parent's end
    first_right = torch.div(pstart(kp, i) + plen, ca, rounding_mode='floor')
    for d in range(4):
        j = first_right + d
        ok = (j < nlev) & torch.tensor(up, device=dev)
        jj = j.clamp(max=ts.hk[ca].shape[1] - 1)
        toks.append(_seg2(ts.hk[ca][b, jj], jj.float() * ca + ca / 2, tc, ca)), masks.append(~ok)
    # e features
    Vp = ts.hk[kp][b, i, 0]
    row = ts.qtab[KI[kp]][ts.doyi[b, tci]]
    qpar = torch.searchsorted(row.contiguous(), Vp[:, None].contiguous()).squeeze(1).float() / 101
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
    qf = qfeat(ts, typ, b, i, up, *a6)
    qf[:, 26] = qf[:, 26] if typ == 'T0' else dg[:, 2]
    toks[0] = torch.cat([qf, e], -1)
    x = torch.stack([F.pad(t, (0, FEAT2 - t.shape[-1])) for t in toks], 1)
    role = torch.tensor([0, 1] + [2 + c for c in range(6) for _ in range(5)] + [8] * 4 + [9] + [10] * 4, device=dev)
    dy, hr = ts.doya[b, tci], 2 * math.pi * tc / 24
    cond = torch.stack([torch.sin(dy), torch.cos(dy), torch.sin(2 * dy), torch.cos(2 * dy),
                        torch.sin(hr), torch.cos(hr), torch.sin(2 * hr), torch.cos(2 * hr)], -1)
    return x, role, torch.stack(masks, 1), cond


class AR2(nn.Module):
    def __init__(self, d=96, heads=4, nblk=3, p=0.1):
        super().__init__()
        self.inp = nn.Linear(FEAT2, d)
        self.role = nn.Embedding(ROLES2, d)
        self.cin = nn.Sequential(nn.Linear(8, d), nn.SiLU(), nn.Linear(d, d))
        self.e_type, self.e_task = nn.Embedding(len(TYPES), d), nn.Embedding(2, d)
        self.blocks = nn.ModuleList([ARBlock(d, heads, p) for _ in range(nblk)])
        self.ln = nn.LayerNorm(d)
        self.head_c = nn.Linear(d, NB)
        self.e_c = nn.Embedding(NB, d)
        self.head_f = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, NB))

    def trunk(self, x, role, mask, cond, typ, task):
        h = self.inp(x) + self.role(role)[None]
        c = F.silu(self.cin(cond) + self.e_type(typ) + self.e_task(task))
        for blk in self.blocks:
            h = blk(h, c, mask)
        return self.ln(h[:, 0])

    def fine(self, hq, cbin):
        return self.head_f(hq + self.e_c(cbin))

    def forward(self, x, role, mask, cond, typ, task, cbin):
        hq = self.trunk(x, role, mask, cond, typ, task)
        return self.head_c(hq), self.fine(hq, cbin)
