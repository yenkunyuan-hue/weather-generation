"""What the split networks (below the daily mean) see, and the networks themselves.

Tokens of one split: the query; the parent; 5 segments (2 before, the one around the split, 2 after) of every coarser level; the 4 values
already drawn on the left; the 6-day spreads and 24-day statistics of the year.
Types: W3 W4 W5 wind (1 d -> 12 h -> 6 h -> 3 h), K1 .. K5 solar (6 d -> 3 h), A6 amplitude of the hours in a 6-h block.

Wind: the share f of the left half is drawn as z = (logit f - mu) / sigma; mu and sigma come from a small network M, the usual daily rhythm."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from windgen.segments import CALM, CONTEXT, KINDS, SPLITS, WEIGHTS, children, n_of, start_of
from windgen.tokens import TokenNet

TYPES = ['K1', 'K2a', 'K2b', 'W3', 'K3', 'W4', 'K4', 'W5', 'K5', 'A6']
TYPE_ID = {t: n for n, t in enumerate(TYPES)}
GROUPS = {'W3': ['W3'], 'W4': ['W4'], 'W5': ['W5'], 'A6': ['A6'], 'K': ['K1', 'K2a', 'K2b', 'K3', 'K4', 'K5']}     # one checkpoint each
AMP_EPS = 1e-3
FEAT, NQUERY = 32, 28


# ------------------------------------------------------------------ networks
class SplitNet(TokenNet):
    """extra: one more number on the query token, n_L / 8 for wind and the line's own variation for the amplitude."""

    def __init__(self, extra=False, d=96):
        super().__init__(FEAT, 10, len(TYPES), 20, d=d, heads=4, nblk=3, p=0.1)
        self.e_site = nn.Embedding(1, d)
        nn.init.zeros_(self.e_site.weight)
        if extra:
            self.cn = nn.Linear(1, d, bias=False)
            nn.init.zeros_(self.cn.weight)

    def trunk(self, x, role, mask, cond, typ, extra=None):
        h = self.inp(x) + self.role(role)[None]
        if extra is not None:
            h = torch.cat([h[:, :1] + self.cn(extra[:, None])[:, None], h[:, 1:]], 1)
        one = torch.zeros(len(x), dtype=torch.long, device=x.device)
        return self.encode(h, F.silu(self.cin(cond) + self.e_type(typ) + self.e_site(one)), mask)

    def forward(self, x, role, mask, cond, typ, cbin, extra=None):
        hq = self.trunk(x, role, mask, cond, typ, extra)
        return self.head_c(hq), self.fine(hq, cbin.clamp_min(0))


def split_net(sd, extra, dev='cuda'):
    """network from a state dict (a starting network has no weight for the extra input yet: zero)."""
    n = SplitNet(extra).to(dev)
    miss = n.load_state_dict(sd, strict=False)
    assert set(miss.missing_keys) <= {'cn.weight'} and not miss.unexpected_keys, miss
    return n


class DailyRhythm(nn.Module):
    """M: mean and log std of the logit share of a wind split, from season, time of day and the neighbouring means."""
    SLOT = {24: 0, 12: 1, 6: 3}                  # 1 + 2 + 4 splits per day

    def __init__(self, w=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(49, w), nn.GELU(), nn.Linear(w, w), nn.GELU(), nn.Linear(w, 2))
        self.register_buffer('ls0', torch.zeros(3))
        self.skip = nn.Linear(28, 2)

    @torch.no_grad()
    def forward(self, ts, kp, b, i, con):
        """splits of parents i (level kp) of rows b -> mu, log sigma, parent mean p and its neighbours."""
        V = ts.hk[kp][..., 0]
        n = torch.div(ts.nh[b], kp, rounding_mode='floor')
        p = V[b, i]
        pL = torch.where(i > 0, V[b, (i - 1).clamp(min=0)], p)
        pR = torch.where(i + 1 < n, V[b, (i + 1).clamp(max=V.shape[1] - 1)], p)
        per = 24 // kp
        day = torch.div(i, per, rounding_mode='floor')
        tc = (i * kp + kp // 2).clamp(max=ts.doyi.shape[1] - 1)
        a = 2 * math.pi * (ts.doyi[b, tc].double() * 24 + (tc % 24).double()) / (24 * 365.25)
        seg = torch.div(day, 6, rounding_mode='floor').clamp(max=ts.m6.shape[1] - 1)
        vm, sl = con['v_mean'], con['step'][str(kp)]
        Q = len(b)
        X = torch.zeros(Q, 49, dtype=torch.float32, device=p.device)
        X[:, (24, 12, 6).index(kp)] = 1
        X[torch.arange(Q, device=p.device), 3 + self.SLOT[kp] + i % per] = 1
        X[:, 10:14] = torch.stack([torch.sin(a), torch.cos(a), torch.sin(2 * a), torch.cos(2 * a)], 1).float()
        X[:, 14] = p / vm
        X[:, 15] = ts.hk[24][b, day, 0] / vm
        X[:, 16] = ts.m6[b, seg] / vm
        X[:, 17] = ts.s6[b, seg] / con['d_std']
        X[:, 18], X[:, 19], X[:, 20] = (p - pL) / sl, (pR - p) / sl, (pL - 2 * p + pR) / sl
        X[:, 21:49] = (X[:, 3:10, None] * X[:, None, 10:14]).reshape(Q, 28)
        f = torch.where(p > 0, .5 - (pR - pL) / (16 * p.clamp_min(1e-6)), torch.full_like(p, .5)).clamp(.05, .95)       # straight line through the neighbours
        o = self.net(X) + self.skip(X[:, 21:49])
        return torch.log(f / (1 - f)) + o[:, 0], self.ls0[X[:, :3].argmax(1)] + o[:, 1], p, pL, pR


def load_rhythm(dev='cuda'):
    m = DailyRhythm()
    m.load_state_dict(torch.load(f'{WEIGHTS}/daily_rhythm.pt', map_location='cpu'))
    return m.to(dev).eval()


# ------------------------------------------------------------------ the years as tensors
class State:
    """a batch of runs, padded to the longest one. hk[level]: (B, n, 5) V, E, Ecs, dw, dk. real=False: only what is known beforehand."""

    def __init__(self, seqs, norm, dev='cuda', real=True):
        self.B, self.dev = len(seqs), dev
        H = max(q['H'] for q in seqs)
        P = lambda a, n: torch.tensor(np.stack([np.pad(x, [(0, n - len(x))] + [(0, 0)] * (x.ndim - 1)) for x in a]), dtype=torch.float32, device=dev)
        self.nh = torch.tensor([q['H'] for q in seqs], device=dev)
        self.hk = {K: torch.stack([P([q['h'][K][c] if real or c == 'Ecs' else np.zeros(len(q['h'][K]['Ecs'])) for q in seqs], n_of(K, H))
                                   for c in ('V', 'E', 'Ecs', 'dw', 'dk')], -1) for K in KINDS}
        self.doya, self.hoda = P([q['doya'] for q in seqs], H), P([q['hoda'] for q in seqs], H)
        self.doyi = torch.tensor(np.stack([np.pad(q['doyi'], (0, H - q['H']), mode='edge') for q in seqs]), device=dev, dtype=torch.long)
        self.given = P([(q['given'] - norm.g_mu) / norm.g_sd for q in seqs], H // 144)
        self.knob = P([(q['knob'] - norm.kn_mu) / norm.kn_sd for q in seqs], H // 144)                  # 24-day statistics
        self.run = P([q['run'] for q in seqs], H // 24) if real else torch.zeros(self.B, H // 24, device=dev)   # run of windy / calm days
        self.qtab = torch.tensor(norm.qtab, dtype=torch.float32, device=dev)
        self.s6 = P([q['given'][:, 0] for q in seqs], H // 144)
        self.m6 = self.hk[144][..., 0].clone()
        self.A6 = P([q['amp'] for q in seqs], H // 6) if real else torch.zeros(self.B, H // 6, device=dev)

    def set_low(self, low=None):
        """low (B, n3): 1 for 3-h blocks below 4.47 m/s; default: from the 3-h means."""
        low = (self.hk[3][..., 0] < CALM).float() if low is None else low
        self.low_cum = torch.cat([torch.zeros(len(low), 1, device=low.device), low.cumsum(1)], 1)
        return self

    def low_count(self, K, b, i):
        """low 3-h blocks in segment i of level K (0 outside) and its length in blocks."""
        m, n3 = K // 3, self.low_cum.shape[1] - 1
        a, e = (i * m).clamp(0, n3), ((i + 1) * m).clamp(0, n3)
        return torch.where(i >= 0, self.low_cum[b, e] - self.low_cum[b, a], torch.zeros_like(a, dtype=self.low_cum.dtype)), e - a


# ------------------------------------------------------------------ input tokens
def segment_token(X, ctr, tc, K):
    V, E, Ecs, dw, dk = X.unbind(-1)
    k = torch.where(Ecs > 0, E / Ecs.clamp_min(1e-6), torch.zeros_like(E))
    off, z = ctr - tc, torch.zeros_like(V)
    return torch.stack([(V - 5.0) / 3.0, k, 4 * dw, 4 * dk, (Ecs > 0).float(), off / 144, (off / K).clamp(-6, 6), z + math.log2(K) / 8, z], -1)


def query(ts, typ, b, i, M, con, amp_norm):
    q = torch.zeros(len(b), NQUERY, device=ts.dev)
    if typ == 'A6':
        q[:, 0] = (ts.hk[3][b, 2 * i, 0] - 5) / 3
        q[:, 1] = (ts.hk[3][b, 2 * i + 1, 0] - 5) / 3
        for d in range(1, 5):
            j = i - d
            q[:, 1 + d] = (torch.log(ts.A6[b, j.clamp(min=0)] + AMP_EPS) - amp_norm[0]) / amp_norm[1] * (j >= 0).float()
        return q
    s = typ[1:]
    kp, ka, _, w, depth = SPLITS[s]
    (_, ia), (kb, ib) = children(s, i)
    q[:, 0], q[:, 1] = w, depth / 6
    if typ[0] == 'W':
        mu, ls, p, pL, pR = M(ts, kp, b, i, con)
        sl, sc = con['step'][str(kp)], con['step'][str(ka)]
        left = ts.hk[ka][b, (ia - 1).clamp(min=0), 0]
        q[:, 2], q[:, 3] = mu, ls
        q[:, 4], q[:, 18], q[:, 19] = (p - pL) / sl, (pR - p) / sl, (pL - 2 * p + pR) / sl
        q[:, 20] = torch.where(ia > 0, (p - left) / sc, torch.zeros_like(p))
        q[:, 21] = (ia > 0).float()
    else:
        P, A, Bc = ts.hk[kp][b, i], ts.hk[ka][b, ia], ts.hk[kb][b, ib]
        q[:, 5] = torch.where(P[:, 2] > 0, A[:, 2] / P[:, 2].clamp_min(1e-6), torch.zeros_like(P[:, 2]))
        q[:, 6] = torch.where(P[:, 0] > 0, w * A[:, 0] / P[:, 0].clamp_min(1e-6), torch.full_like(P[:, 0], w))
        q[:, 7], q[:, 8] = (A[:, 2] > 0).float(), (Bc[:, 2] > 0).float()
    return q


def split_inputs(ts, typ, b, i, M, con, amp_norm, drop=None):
    """split i of rows b -> x (Q, tokens, features), roles, mask (True = absent), condition (season, hour).
    drop (Q, 3): 1 = hide the 24-day statistics / the 6-day spreads / the derived numbers."""
    if typ == 'A6':
        kp, ca, ia, depth = 6, 3, 2 * i, 5
    else:
        kp, ca, _, _, depth = SPLITS[typ[1:]]
        ia = children(typ[1:], i)[0][1]
    Q, dev = len(b), ts.dev
    dg = drop if drop is not None else torch.zeros(Q, 3, device=dev)
    here = torch.zeros(Q, dtype=torch.bool, device=dev)
    tc = start_of(kp, i).float() + kp / 2
    tci = tc.long().clamp(max=ts.doya.shape[1] - 1)
    toks, masks = [None, segment_token(ts.hk[kp][b, i], tc, tc, kp)], [here, here]
    horizon = (torch.div(tc, 144, rounding_mode='floor') + 1) * 144
    for K in CONTEXT:
        for d in (-2, -1, 0, 1, 2):
            j = torch.div(tc, K, rounding_mode='floor').long() + d
            ok = (j >= 0) & ((j + 1) * K <= ts.nh[b]) & (K > ca)
            if depth < 3 and K < 144:                                    # solar above the day: the segments after this one are not drawn yet
                ok = ok & ((j + 1) * K <= horizon)
            jj = j.clamp(0, ts.hk[K].shape[1] - 1)
            toks.append(segment_token(ts.hk[K][b, jj], jj.float() * K + K / 2, tc, K)), masks.append(~ok)
    for d in (1, 2, 3, 4):
        j = ia - d
        jj = j.clamp(min=0)
        toks.append(segment_token(ts.hk[ca][b, jj], jj.float() * ca + ca / 2, tc, ca)), masks.append(~(j >= 0))
    n6 = torch.div(ts.nh[b], 144, rounding_mode='floor')
    j6 = torch.div(tc, 144, rounding_mode='floor').long().clamp(max=ts.given.shape[1] - 1)
    gs = [ts.given[b, (j6 + d).clamp(0, ts.given.shape[1] - 1)] * ((j6 + d >= 0) & (j6 + d < n6)).float()[:, None] for d in (-1, 0, 1)]
    toks.append(torch.cat([torch.cat(gs, -1) * (1 - dg[:, 1:2]), ts.knob[b, j6] * (1 - dg[:, 0:1]), dg[:, :2]], -1)), masks.append(here)
    row = ts.qtab[KINDS.index(kp)][ts.doyi[b, tci]]
    rank = torch.searchsorted(row.contiguous(), ts.hk[kp][b, i, 0][:, None].contiguous()).squeeze(1).float() / 101      # rank of the parent in the season
    tdw, tdk, run = (torch.zeros(Q, device=dev) for _ in range(3))
    if depth >= 3:                                                       # how uneven the splits of this day were so far
        day = torch.div(tc, 24, rounding_mode='floor').long()
        sw, sk, cnt = 0, 0, 0
        for K in (12, 6, 3):
            if K < ca:
                continue
            idx = day[:, None] * (24 // K) + torch.arange(24 // K, device=dev)
            m = torch.ones_like(idx, dtype=torch.float32) if K > ca else (idx < ia[:, None]).float()
            X = ts.hk[K][b[:, None], idx]
            sw, sk, cnt = sw + (X[..., 3] * m).sum(1), sk + (X[..., 4] * m).sum(1), cnt + m.sum(1)
        tdw, tdk = 4 * sw / cnt.clamp_min(1), 4 * sk / cnt.clamp_min(1)
        run = ts.run[b, day.clamp(max=ts.run.shape[1] - 1)]
    q = query(ts, typ, b, i, M, con, amp_norm)
    q[:, 27] = dg[:, 2]
    toks[0] = torch.cat([q, torch.stack([rank, tdw, tdk, run], -1) * (1 - dg[:, 2:3])], -1)
    x = torch.stack([F.pad(t, (0, FEAT - t.shape[-1])) for t in toks], 1)
    role = torch.tensor([0, 1] + [2 + c for c in range(6) for _ in range(5)] + [8] * 4 + [9], device=dev)
    dy, hr = ts.doya[b, tci], 2 * math.pi * tc / 24
    sd, cd, sh, ch = torch.sin(dy), torch.cos(dy), torch.sin(hr), torch.cos(hr)
    cond = torch.stack([sd, cd, torch.sin(2 * dy), torch.cos(2 * dy), sh, ch, torch.sin(2 * hr), torch.cos(2 * hr), sd * sh, sd * ch, cd * sh, cd * ch], -1)
    return x, role, torch.stack(masks, 1), F.pad(cond, (0, 8))


def wind_inputs(ts, typ, b, i, M, con, amp_norm, drop=None):
    """inputs of W3 / W4 / W5: of the calm only n_L, the day's number of low 3-h blocks, never where they are -> inputs, n_L / 8."""
    x, role, mask, cond = split_inputs(ts, typ, b, i, M, con, amp_norm, drop)
    nl = ts.low_count(24, b, torch.div(i * SPLITS[typ[1:]][0], 24, rounding_mode='floor'))[0] / 8
    x[:, 0, 5:9] = nl[:, None]
    return x, role, mask, cond, nl.float()


# ------------------------------------------------------------------ boundary weight
def boundary_logw(w, e):
    """w: fitted coefficients; e (..., 3): steps left child -> a, a -> b, b -> next parent in units of the typical step -> log weight."""
    T = lambda a: torch.as_tensor(a, dtype=e.dtype, device=e.device)
    A, t = e.abs(), w['thr']
    big = torch.stack([A[..., 0] > t[0], A[..., 0] > t[1], A[..., 1] > t[2], A[..., 1] > t[3]], -1).to(e.dtype)
    phi = torch.cat([e, A, e ** 2, big], -1)
    return (((phi - T(w['mu'])) / T(w['sd'])) @ T(w['coef']) + w['b0']).clamp(w['lo'], w['hi'])
