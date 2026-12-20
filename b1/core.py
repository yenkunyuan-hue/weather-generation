"""Model 1 / B1 (task 2026-12-11): split-by-level discrete AR (6 d -> 3 h) + diffusion for the 1 h texture.

Shares f in (0, 1) per binary split (wind: f = w_a V_a / V_p; k: f = E_a / E_p, E = sum GHI over the segment).
Night: GHI_cs <= 20 W/m2 counts as night (cs and GHI set to 0 there), as everywhere else in the repo.
Kinds (segment lengths in h): 144 72 48 24 12 6 3 2 1; 48 = days 2-3 of a 3-d segment, 2 = hours 2-3 of a 3-h one.
Train = years < 2019, holdout = 2019-2020, evaluation = 2021-2025. All statistics from the train years.
"""
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA = os.environ.get('TL_DATA', 'dataset_v3')
NIGHT, CALM, T = 20.0, 4.47, 576
KINDS = [144, 72, 48, 24, 12, 6, 3, 2, 1]
KI = {k: n for n, k in enumerate(KINDS)}
CANON = [144, 72, 24, 12, 6, 3]           # context levels
# name, parent kind, child a kind, child b kind, w_a, child canonical kind
SPL = [('L1', 144, 72, 72, .5), ('L2a', 72, 24, 48, 1 / 3), ('L2b', 48, 24, 24, .5), ('L3', 24, 12, 12, .5),
       ('L4', 12, 6, 6, .5), ('L5', 6, 3, 3, .5), ('L6a', 3, 1, 2, 1 / 3), ('L6b', 2, 1, 1, .5)]
NS, NB = len(SPL), 32
LEVEL_OF = [1, 2, 2, 3, 4, 5, 6, 6]
TRAIN_END, HOLD_END = np.datetime64('2019-01-01T00', 'h'), np.datetime64('2021-01-01T00', 'h')


# ---------------------------------------------------------------- data
def load_series(data_dir=DATA):
    t0s, parts = [], []
    for s in ('train', 'val', 'test'):
        st = np.load(f'{data_dir}/{s}_start_time.npy').astype('datetime64[h]')
        parts.append((st, np.load(f'{data_dir}/{s}.npy'), np.load(f'{data_dir}/{s}_clearsky.npy')))
    t0 = min(p[0].min() for p in parts)
    L = int((max(p[0].max() for p in parts) + T - t0).astype(int))
    v, g, c = (np.full(L, np.nan) for _ in range(3))
    for st, raw, cs in parts:
        for w, q, a in zip(raw, cs, (st - t0).astype(int)):
            v[a:a + T], g[a:a + T], c[a:a + T] = w[:, 0], w[:, 1], q
    return t0, v, g, c


class Series:
    def __init__(self, data_dir=DATA):
        self.t0, self.v, g, c = load_series(data_dir)
        assert self.t0.astype(np.int64) % 24 == 0
        day = c > NIGHT
        self.cs = np.where(day, c, 0.)
        self.ghi = np.where(day, np.clip(g, 0, None), 0.)

    def at(self, t):
        return int((np.datetime64(t, 'h') - self.t0).astype(int))

    def span(self, a, b, pad=False):
        """hours [a, b) as (v, ghi, cs); with pad, hours past the data repeat the last day (2025 + 1 day)."""
        n = len(self.v)
        out = []
        for x in (self.v, self.ghi, self.cs):
            if b <= n:
                y = x[a:b].copy()
            else:
                assert pad
                y = np.concatenate([x[a:n], np.tile(x[n - 24:n], (b - n + 23) // 24)[:b - n]])
            out.append(y)
        assert np.isfinite(out[0]).all() and np.isfinite(out[2]).all()
        return out


def time_feats(t0, H):
    """per hour: doy angle, hour angle (UTC)."""
    t = np.datetime64(t0, 'h') + np.arange(H)
    yr = t.astype('datetime64[Y]')
    ylen = ((yr + 1).astype('datetime64[h]') - yr.astype('datetime64[h]')).astype(np.float64)
    doyf = (t - yr.astype('datetime64[h]')).astype(np.float64) / ylen
    doyi = (t.astype('datetime64[D]') - yr.astype('datetime64[D]')).astype(np.int64)
    hod = (t.astype(np.int64) % 24).astype(np.float64)
    return 2 * np.pi * doyf, 2 * np.pi * hod / 24, doyi


def harm(a):
    return np.stack([np.sin(a), np.cos(a), np.sin(2 * a), np.cos(2 * a)], -1)


# ---------------------------------------------------------------- hierarchy (numpy)
def n_of(kind, H):
    return H // 72 if kind == 48 else H // 3 if kind == 2 else H // kind


def start_of(kind, i):
    return 72 * i + 24 if kind == 48 else 3 * i + 1 if kind == 2 else kind * i


def agg(x, kind):
    if kind == 48:
        return x.reshape(-1, 72)[:, 24:].sum(1)
    if kind == 2:
        return x.reshape(-1, 3)[:, 1:].sum(1)
    return x.reshape(-1, kind).sum(1)


def children(s, i):
    name, kp, ka, kb, w = SPL[s]
    if name == 'L2a':
        return (24, 3 * i), (48, i)
    if name == 'L2b':
        return (24, 3 * i + 1), (24, 3 * i + 2)
    if name == 'L6a':
        return (1, 3 * i), (2, i)
    if name == 'L6b':
        return (1, 3 * i + 1), (1, 3 * i + 2)
    return (ka, 2 * i), (kb, 2 * i + 1)


def hier_real(v, ghi, cs):
    """hourly arrays (H multiple of 144) -> dict kind -> dict V, E, Ecs, dw, dk ; and per split f values."""
    H = len(v)
    assert H % 144 == 0
    h = {}
    for K in KINDS:
        L = 48 if K == 48 else 2 if K == 2 else K
        h[K] = dict(V=agg(v, K) / L, E=agg(ghi, K), Ecs=agg(cs, K), dw=np.zeros(n_of(K, H)), dk=np.zeros(n_of(K, H)))
    f = {}
    for s, (name, kp, ka, kb, w) in enumerate(SPL):
        P = h[kp]
        i = np.arange(len(P['V']))
        (ka_, ia), (kb_, ib) = children(s, i)
        A, B = h[ka_], h[kb_]
        vw_ok = P['V'] > 0
        fw = np.where(vw_ok, w * A['V'][ia] / np.where(vw_ok, P['V'], 1), w)
        r = np.where(P['Ecs'] > 0, A['Ecs'][ia] / np.where(P['Ecs'] > 0, P['Ecs'], 1), 0.)
        k_ok = (A['Ecs'][ia] > 0) & (B['Ecs'][ib] > 0) & (P['E'] > 0)
        fk = np.where(P['E'] > 0, A['E'][ia] / np.where(P['E'] > 0, P['E'], 1), r)
        for X, ii in ((A, ia), (B, ib)):
            X['dw'][ii] = np.abs(fw - w)
            X['dk'][ii] = np.where(k_ok, np.abs(fk - r), 0.)
        f[s] = dict(fw=fw, fk=fk, r=r, w_ok=vw_ok, k_ok=k_ok)
    return h, f


def rebuild(V6, E6, Ecs, fdict, upto):
    """top-down reconstruction from 6-d V, E and per-split f (numpy); Ecs: dict kind -> array. Splits 0..upto-1."""
    V, E = {144: V6.copy()}, {144: E6.copy()}
    for K in KINDS[1:]:
        V[K], E[K] = np.zeros(len(Ecs[K])), np.zeros(len(Ecs[K]))
    for s in range(upto):
        name, kp, ka, kb, w = SPL[s]
        i = np.arange(len(V[kp]))
        (ka_, ia), (kb_, ib) = children(s, i)
        fw, fk = fdict[s]['fw'], fdict[s]['fk']
        V[ka_][ia] = fw * V[kp] / w
        V[kb_][ib] = (1 - fw) * V[kp] / (1 - w)
        E[ka_][ia] = fk * E[kp]
        E[kb_][ib] = (1 - fk) * E[kp]
    return V, E


def kfrom(E, Ecs):
    return np.where(Ecs > 0, E / np.where(Ecs > 0, Ecs, 1), 0.)


def knob6(v, ghi, cs, n6):
    """per 6-d segment: [s6, sK6] and the 24-d window knob (window = 4 consecutive segments, from segment 0)."""
    d = v.reshape(-1, 24).mean(1)
    kd = kfrom(ghi.reshape(-1, 24).sum(1), cs.reshape(-1, 24).sum(1))
    s6 = d.reshape(n6, 6).std(1)
    sk6 = kd.reshape(n6, 6).std(1)
    kn = np.zeros((n6, 6))
    for w0 in range(0, n6, 4):
        a, b = w0 * 144, min(n6, w0 + 4) * 144
        dd = v[a:b].reshape(-1, 24).mean(1)
        kn[w0:w0 + 4] = [dd.mean(), dd.std(), *np.quantile(v[a:b], [.1, .25, .5]), kfrom(ghi[a:b].sum(), cs[a:b].sum())]
    return np.stack([s6, sk6], 1), kn


def run_len(V24, doyi_day, med):
    """signed run length (days) of daily mean above (+) / below (-) the seasonal median, including the day."""
    s = np.where(V24 > med[doyi_day], 1, -1)
    out = np.zeros(len(s))
    c = 0
    for j in range(len(s)):
        c = c + s[j] if j and np.sign(c) == s[j] else s[j]
        out[j] = c
    return np.clip(out, -30, 30) / 10


# ---------------------------------------------------------------- sequences (one continuous run, one phase)
class Stats:
    """everything fit on the train sequences."""


def make_seq(S, t_start, ndays, pad=False):
    a = S.at(t_start)
    H = ndays * 24
    v, g, c = S.span(a, a + H, pad)
    h, f = hier_real(v, g, c)
    n6 = H // 144
    sg, kn = knob6(v, g, c, n6)
    doya, hoda, doyi = time_feats(t_start, H)
    return dict(t0=np.datetime64(t_start, 'h'), H=H, v=v, ghi=g, cs=c, h=h, f=f, given=sg, knob=kn,
                doya=doya, hoda=hoda, doyi=doyi)


def train_seqs(S, end, start=None, phases=range(6)):
    start = np.datetime64(start or S.t0, 'h')
    out = []
    for p in phases:
        t = start + 24 * p
        nd = int((end - t).astype(int)) // 24 // 6 * 6
        out.append(make_seq(S, t, nd))
    return out


def fit_stats(seqs):
    st = Stats()
    v = np.concatenate([q['v'] for q in seqs])
    st.mu, st.sd = float(v.mean()), float(v.std())
    g = np.concatenate([q['given'] for q in seqs])
    kn = np.concatenate([q['knob'] for q in seqs])
    st.g_mu, st.g_sd = g.mean(0), g.std(0)
    st.kn_mu, st.kn_sd = kn.mean(0), kn.std(0)
    # seasonal quantile tables (doy +-30 d) of segment mean wind per kind
    st.qtab = np.zeros((len(KINDS), 366, 101))
    for K in KINDS:
        vals, doys = [], []
        for q in seqs:
            Vk = q['h'][K]['V']
            ctr = np.array([start_of(K, i) for i in range(len(Vk))]) + (48 if K == 48 else 2 if K == 2 else K) // 2
            vals.append(Vk), doys.append(q['doyi'][np.minimum(ctr, q['H'] - 1)])
        vals, doys = np.concatenate(vals), np.concatenate(doys)
        if len(vals) > 200000:
            sel = np.random.default_rng(0).choice(len(vals), 200000, replace=False)
            vals, doys = vals[sel], doys[sel]
        for d in range(366):
            dd = np.abs(((doys - d + 183) % 366) - 183) <= 30
            st.qtab[KI[K], d] = np.quantile(vals[dd], np.linspace(0, 1, 101))
    st.med24 = st.qtab[KI[24], :, 50]
    # bins per split, per var
    st.edges = np.zeros((NS, 2, NB + 1))
    st.outer = np.zeros((NS, 2, 2, 2048))
    rng = np.random.default_rng(1)
    for s in range(NS):
        for j, (key, ok) in enumerate((('fw', 'w_ok'), ('fk', 'k_ok'))):
            x = np.concatenate([q['f'][s][key][q['f'][s][ok]] for q in seqs])
            e = np.quantile(x, np.linspace(0, 1, NB + 1))
            st.edges[s, j] = e
            for o, sel in enumerate((x <= e[1], x >= e[-2])):
                st.outer[s, j, o] = rng.choice(x[sel], 2048)
    for q in seqs:
        add_derived(q, st)
    return st


def to_bin(x, e):
    return np.clip(np.searchsorted(e[1:-1], x, side='right'), 0, NB - 1)


def from_bin(b, s, j, st, rng):
    e = st.edges[s, j]
    u = rng.random(np.shape(b))
    x = e[b] + u * (e[b + 1] - e[b])
    lo, hi = b == 0, b == NB - 1
    x[lo] = rng.choice(st.outer[s, j, 0], lo.sum())
    x[hi] = rng.choice(st.outer[s, j, 1], hi.sum())
    return x


def add_derived(q, st):
    q['run'] = run_len(q['h'][24]['V'], q['doyi'][::24], st.med24)
    for s in range(NS):
        q['f'][s]['bw'] = to_bin(q['f'][s]['fw'], st.edges[s, 0])
        q['f'][s]['bk'] = to_bin(q['f'][s]['fk'], st.edges[s, 1])


# ---------------------------------------------------------------- torch state for token building
FEAT = 16
ROLES = 10      # 0 query, 1 parent, 2..7 coarse CANON levels, 8 same level, 9 given


class TState:
    """per-sequence tensors on device, padded to the longest sequence. hk[K]: (B, N, 5) V E Ecs dw dk."""

    def __init__(self, seqs, st, dev, real=True):
        self.B, self.dev = len(seqs), dev
        Hm = max(q['H'] for q in seqs)
        self.nh = torch.tensor([q['H'] for q in seqs], device=dev)
        P = lambda arrs, n, w=None: torch.tensor(np.stack([np.pad(a, [(0, n - len(a))] + [(0, 0)] * (a.ndim - 1))
                                                           for a in arrs]), dtype=torch.float32, device=dev)
        self.hk = {}
        for K in KINDS:
            n = n_of(K, Hm)
            cols = []
            for nm in ('V', 'E', 'Ecs', 'dw', 'dk'):
                cols.append(P([q['h'][K][nm] if (real or nm == 'Ecs') else np.zeros(len(q['h'][K]['Ecs']))
                               for q in seqs], n))
            self.hk[K] = torch.stack(cols, -1)
        self.doya, self.hoda = P([q['doya'] for q in seqs], Hm), P([q['hoda'] for q in seqs], Hm)
        self.doyi = torch.tensor(np.stack([np.pad(q['doyi'], (0, Hm - q['H']), mode='edge') for q in seqs]),
                                 device=dev, dtype=torch.long)
        g = [(q['given'] - st.g_mu) / st.g_sd for q in seqs]
        kn = [(q['knob'] - st.kn_mu) / st.kn_sd for q in seqs]
        self.given, self.knob = P(g, Hm // 144), P(kn, Hm // 144)
        self.run = P([q['run'] for q in seqs], Hm // 24) if real else torch.zeros(self.B, Hm // 24, device=dev)
        self.qtab = torch.tensor(st.qtab, dtype=torch.float32, device=dev)
        self.mu, self.sd = st.mu, st.sd


def _seg(X, j, n_ok, ctr, tc, K):
    """X (Q, 5) rows -> features (Q, FEAT) for segment tokens."""
    V, E, Ecs, dw, dk = X.unbind(-1)
    kv = (Ecs > 0).float()
    k = torch.where(Ecs > 0, E / Ecs.clamp_min(1e-6), torch.zeros_like(E))
    off = ctr - tc
    z = torch.zeros_like(V)
    return torch.stack([(V - 5.0) / 3.0, k, 4 * dw, 4 * dk, kv, off / 144, (off / K).clamp(-6, 6), z + math.log2(K) / 8,
                        z, z, z, z, z, z, z, z], -1)


def build(ts, s, b, i, var, fw=None, drop=None):
    """tokens for queries (split s, sequence b, parent i, var 0 wind / 1 k).
    returns x (Q, 37, FEAT), role (37,), mask (Q, 37) True = ignore, cond feats (Q, 8)."""
    name, kp, ka, kb, w = SPL[s]
    Q, dev = len(b), ts.dev
    (ka_, ia), (kb_, ib) = children(s, i)
    ca = ka_                                            # canonical child kind of child a (24 for L2, 1 for L6)
    plen = 48 if kp == 48 else 2 if kp == 2 else kp
    ps = 72 * i + 24 if kp == 48 else 3 * i + 1 if kp == 2 else kp * i
    tc = ps.float() + plen / 2
    tci = tc.long().clamp(max=ts.doya.shape[1] - 1)
    toks, masks = [], []
    # query placeholder (filled below), parent
    P = ts.hk[kp][b, i]
    toks.append(None), masks.append(torch.zeros(Q, dtype=torch.bool, device=dev))
    toks.append(_seg(P, i, None, tc, tc, plen)), masks.append(torch.zeros(Q, dtype=torch.bool, device=dev))
    # coarse levels
    for K in CANON:
        for d in (-2, -1, 0, 1, 2):
            j = torch.div(tc, K, rounding_mode='floor').long() + d
            ok = (j >= 0) & ((j + 1) * K <= ts.nh[b]) & torch.tensor(K > ca, device=dev)
            jj = j.clamp(0, ts.hk[K].shape[1] - 1)
            toks.append(_seg(ts.hk[K][b, jj], jj, None, jj.float() * K + K / 2, tc, K)), masks.append(~ok)
    # same level, left 4
    for d in (1, 2, 3, 4):
        j = ia - d
        ok = j >= 0
        jj = j.clamp(min=0)
        toks.append(_seg(ts.hk[ca][b, jj], jj, None, jj.float() * ca + ca / 2, tc, ca)), masks.append(~ok)
    # given token
    j6 = torch.div(tc, 144, rounding_mode='floor').long().clamp(max=ts.given.shape[1] - 1)
    n6 = torch.div(ts.nh[b], 144, rounding_mode='floor')
    gs = []
    for d in (-1, 0, 1):
        j = j6 + d
        ok = ((j >= 0) & (j < n6)).float()[:, None]
        gs.append(ts.given[b, j.clamp(0, ts.given.shape[1] - 1)] * ok)
    kn = ts.knob[b, j6]
    dg = drop if drop is not None else torch.zeros(Q, 3, device=dev)
    gfe = torch.cat([torch.cat(gs, -1) * (1 - dg[:, 1:2]), kn * (1 - dg[:, 0:1]), dg[:, :2]], -1)
    toks.append(gfe), masks.append(torch.zeros(Q, dtype=torch.bool, device=dev))
    # query features: (e) state features
    V_p = P[:, 0]
    kix = KI[kp]
    row = ts.qtab[kix][ts.doyi[b, tci]]                             # (Q, 101)
    qpar = torch.searchsorted(row.contiguous(), V_p[:, None].contiguous()).squeeze(1).float() / 101
    lvl = LEVEL_OF[s]
    tdw = torch.zeros(Q, device=dev)
    tdk = torch.zeros(Q, device=dev)
    run = torch.zeros(Q, device=dev)
    if lvl >= 3:
        day = torch.div(tc, 24, rounding_mode='floor').long()
        sw, sk_, cnt = 0, 0, 0
        for K in (12, 6, 3, 1):
            if K < ca:
                continue
            n = 24 // K
            idx = day[:, None] * n + torch.arange(n, device=dev)
            m = torch.ones_like(idx, dtype=torch.float32) if K > ca else (idx < ia[:, None]).float()
            X = ts.hk[K][b[:, None], idx]
            sw = sw + (X[..., 3] * m).sum(1)
            sk_ = sk_ + (X[..., 4] * m).sum(1)
            cnt = cnt + m.sum(1)
        tdw, tdk = 4 * sw / cnt.clamp_min(1), 4 * sk_ / cnt.clamp_min(1)
        run = ts.run[b, day.clamp(max=ts.run.shape[1] - 1)]
    A = ts.hk[ka_][b, ia]
    Bc = ts.hk[kb_][b, ib]
    r = torch.where(P[:, 2] > 0, A[:, 2] / P[:, 2].clamp_min(1e-6), torch.zeros_like(V_p))
    isk = (var == 1).float()
    fwv = (fw if fw is not None else torch.zeros(Q, device=dev)) * isk
    de = dg[:, 2]
    e = torch.stack([qpar, tdw, tdk, run], -1) * (1 - de[:, None])
    z = torch.zeros(Q, device=dev)
    qf = torch.stack([isk, z + w, r * isk, fwv, (A[:, 2] > 0).float() * isk, (Bc[:, 2] > 0).float() * isk,
                      de, z + lvl / 6, z, z, z, z], -1)
    toks[0] = torch.cat([qf, e], -1)
    x = torch.stack([F.pad(t, (0, FEAT - t.shape[-1])) for t in toks], 1)
    mask = torch.stack(masks, 1)
    role = torch.tensor([0, 1] + [2 + c for c in range(6) for _ in range(5)] + [8] * 4 + [9], device=dev)
    cond = torch.cat([torch.stack([torch.sin(ts.doya[b, tci]), torch.cos(ts.doya[b, tci]),
                                   torch.sin(2 * ts.doya[b, tci]), torch.cos(2 * ts.doya[b, tci])], -1),
                      torch.stack([torch.sin(2 * math.pi * tc / 24), torch.cos(2 * math.pi * tc / 24),
                                   torch.sin(4 * math.pi * tc / 24), torch.cos(4 * math.pi * tc / 24)], -1)], -1)
    return x, role, mask, cond


# ---------------------------------------------------------------- AR network
class ARBlock(nn.Module):
    def __init__(self, d, h, p):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d, elementwise_affine=False), nn.LayerNorm(d, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(p), nn.Linear(4 * d, d))
        self.ada = nn.Linear(d, 6 * d)
        nn.init.zeros_(self.ada.weight), nn.init.zeros_(self.ada.bias)
        self.drop = nn.Dropout(p)

    def forward(self, x, c, mask):
        a1, s1, g1, a2, s2, g2 = self.ada(c)[:, None].chunk(6, -1)
        h = self.ln1(x) * (1 + s1) + a1
        x = x + (1 + g1) * self.drop(self.attn(h, h, h, key_padding_mask=mask, need_weights=False)[0])
        h = self.ln2(x) * (1 + s2) + a2
        return x + (1 + g2) * self.drop(self.mlp(h))


class AR(nn.Module):
    def __init__(self, d=96, heads=4, nblk=3, p=0.1):
        super().__init__()
        self.inp = nn.Linear(FEAT, d)
        self.role = nn.Embedding(ROLES, d)
        self.cin = nn.Sequential(nn.Linear(8, d), nn.SiLU(), nn.Linear(d, d))
        self.e_split, self.e_var = nn.Embedding(NS, d), nn.Embedding(2, d)
        self.blocks = nn.ModuleList([ARBlock(d, heads, p) for _ in range(nblk)])
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, NB))

    def forward(self, x, role, mask, cond, s, var):
        h = self.inp(x) + self.role(role)[None]
        s = torch.full_like(var, s) if isinstance(s, int) else s
        c = F.silu(self.cin(cond) + self.e_split(s) + self.e_var(var))
        for blk in self.blocks:
            h = blk(h, c, mask)
        return self.out(h[:, 0])


def nparams(m):
    return sum(p.numel() for p in m.parameters())
