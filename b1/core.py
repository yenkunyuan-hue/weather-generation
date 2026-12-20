"""Segments, features and basic network block.
Levels (segment lengths in h): 144 72 48 24 12 6 3 2 1; 48 = days 2-3 of a 3-d segment, 2 = hours 2-3 of a 3-h one. Every level is a binary
split of the one above (wind: shares of the mean; solar: shares of the energy).
Night: clear-sky GHI <= 20 W/m2 (GHI set to 0). Training = years < 2019, holdout = 2019-2020, evaluation = 2021-2025; all statistics from
the training years."""

import numpy as np
import torch
import torch.nn as nn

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


def time_feats(t0, H):
    """per hour: doy angle, hour angle (UTC)."""
    t = np.datetime64(t0, 'h') + np.arange(H)
    yr = t.astype('datetime64[Y]')
    ylen = ((yr + 1).astype('datetime64[h]') - yr.astype('datetime64[h]')).astype(np.float64)
    doyf = (t - yr.astype('datetime64[h]')).astype(np.float64) / ylen
    doyi = (t.astype('datetime64[D]') - yr.astype('datetime64[D]')).astype(np.int64)
    hod = (t.astype(np.int64) % 24).astype(np.float64)
    return 2 * np.pi * doyf, 2 * np.pi * hod / 24, doyi


# ---------------------------------------------------------------- hierarchy (numpy)
def n_of(kind, H):
    return H // 72 if kind == 48 else H // 3 if kind == 2 else H // kind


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


def to_bin(x, e):
    return np.clip(np.searchsorted(e[1:-1], x, side='right'), 0, NB - 1)


def add_derived(q, st):
    q['run'] = run_len(q['h'][24]['V'], q['doyi'][::24], st.med24)
    for s in range(NS):
        q['f'][s]['bw'] = to_bin(q['f'][s]['fw'], st.edges[s, 0])
        q['f'][s]['bk'] = to_bin(q['f'][s]['fk'], st.edges[s, 1])


# ---------------------------------------------------------------- torch state for token building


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
