"""B20 shared pieces: columns F / C24 / C12 / C24s (user 2026-12-18).
The state layer runs as it is (its day counts n_L and its internal pattern; the pattern only chains the previous day's last state,
it is not given to W3-W5). W3-W5 get, in query slots 5-8 (B9's low shares):
  F            all four = n_L of the parent's day / 8; new zero-init input n_L / 8; no state mask
  C24 / C24s   slots 5, 6 = c_parent / K_parent (both children the same: the split is not known yet), slots 7, 8 = c / K of the previous /
               next parent at the same level (0 outside the series, as B9); new zero-init input c_parent / K_parent
  C12          W3 as S1 (pattern), W4 / W5 as C24
Counts below the day come from the count splits (learned classifiers, one per level) in generation, from the real states in training.
Feasibility (only the 4.47 rule): a block of K 3-h blocks with c low ones and mean m: c = K -> m < 4.47; c < K -> m >= 4.47 (K - c) / K."""
import torch
import torch.nn as nn
import torch.nn.functional as F

import b1.b13_train as T
from b1.b16_w import NbLow
from b1.b3core import LI
from b1.b6core import WT
from b1.core import CALM, SPL

dev = 'cuda'
COLS = ('F', 'C24', 'C12', 'C24s')
RULE = {'col': None}
CV = {'v': None}


def masked(col):
    return col in ('C24', 'C12')


def trains(col):
    """W types fine-tuned and count-split levels (s of the W split it follows) of a column."""
    return {'F': (('W3', 'W4', 'W5'), ()), 'C24': (('W3', 'W4', 'W5'), (3, 4)), 'C24s': (('W3', 'W4', 'W5'), (3, 4)),
            'C12': (('W4', 'W5'), (4,))}[col]


# ------------------------------------------------------------------ counts
def cnt_c3(ts, K, b, idx):
    """low 3-h blocks of block idx (level K hours) from ts.c3 (real states in training, the state layer's pattern in generation)."""
    m = K // 3
    n3 = ts.c3.shape[1]
    idx = torch.as_tensor(idx, device=ts.c3.device).expand(len(b)) if not torch.is_tensor(idx) or idx.dim() == 0 else idx
    a, e = (idx * m).clamp(0, n3), ((idx + 1) * m).clamp(0, n3)
    return torch.where(idx >= 0, ts.c3cs[b, e] - ts.c3cs[b, a], torch.zeros_like(a, dtype=ts.c3cs.dtype))


def cnt(ts, K, b, idx):
    """count of block idx at level K. Day level (and 12 h in C12): ts.c3. Below: the count-split store ts.b20cs[K] (count + 1; 0 = unknown);
    unknown -> the day's n_L share (n_L / 8 x K / 3). Training (no store): the real states."""
    col = RULE['col']
    if K == 24 or not hasattr(ts, 'b20cs') or (col == 'C12' and K == 12):
        return cnt_c3(ts, K, b, idx)
    idx = torch.as_tensor(idx, device=ts.c3.device).expand(len(b)) if not torch.is_tensor(idx) or idx.dim() == 0 else idx
    S = ts.b20cs[K]
    ok = (idx >= 0) & (idx < S.shape[1])
    v = S[b, idx.clamp(0, S.shape[1] - 1)] - 1
    day = torch.div(idx.clamp_min(0) * K, 24, rounding_mode='floor')
    fb = cnt_c3(ts, 24, b, day) / 8 * (K // 3)
    return torch.where(ok & (v >= 0), v.to(fb.dtype), fb)


def feas(m, c, K):
    """m (...) mean, c (...) count (same shape or broadcast) -> bool feasible."""
    return ((c == K) & (m < CALM)) | ((c < K) & (c >= 0) & (m >= CALM * (K - c) / K))


def bounds(m, K):
    """feasible counts of a block with mean m form [lo, hi]."""
    lo = torch.ceil(K * (1 - m / CALM) - 1e-9).clamp(0, K)
    hi = torch.where(m < CALM, torch.full_like(m, K), torch.full_like(m, K - 1))
    lo = torch.where(m < CALM, lo.clamp_min(1), lo)
    return lo, hi


# ------------------------------------------------------------------ token slots (build9 wrapper)
def fill(ts, typ, b, i, q):
    col = RULE['col']
    s = WT[typ]
    kp = SPL[s][1]
    if col == 'F':
        day = torch.div(torch.as_tensor(i, device=q.device) * kp, 24, rounding_mode='floor')
        sh = cnt_c3(ts, 24, b, day if day.dim() else day.expand(len(b))) / 8
        for k in (5, 6, 7, 8):
            q[:, k] = sh
        CV['v'] = sh.float()
        return
    Kp = kp // 3
    i = torch.as_tensor(i, device=q.device)
    i = i.expand(len(b)) if i.dim() == 0 else i
    npar = torch.div(ts.nh[b], kp, rounding_mode='floor')
    cp = cnt(ts, kp, b, i) / Kp
    q[:, 5], q[:, 6] = cp, cp
    q[:, 7] = torch.where(i > 0, cnt(ts, kp, b, i - 1) / Kp, torch.zeros_like(cp))
    q[:, 8] = torch.where(i + 1 < npar, cnt(ts, kp, b, i + 1) / Kp, torch.zeros_like(cp))
    CV['v'] = cp.float()


def patch_build():
    import b1.b9_gen as B9
    import b1.b9_low as BL
    orig = getattr(BL, '_b20_orig', BL.build9)
    BL._b20_orig = orig

    def build20(ts, typ, b, i, m, st, drop=None, a6=(0., 1.)):
        x, role, mask, cond = orig(ts, typ, b, i, m, st, drop, a6)
        CV['v'] = None
        col = RULE['col']
        if col and typ in WT and not (col == 'C12' and typ == 'W3'):
            fill(ts, typ, b, i, x[:, 0])
        return x, role, mask, cond
    BL.build9 = build20
    B9.build9 = build20


# ------------------------------------------------------------------ W net with the new input
class CntLow(NbLow):
    """NbLow (B16's frozen zero neighbour input) + zero-init Linear(1, d) of CV (the parent's count share / n_L share) on the query token."""

    def __init__(self, nsite, **k):
        super().__init__(nsite, **k)
        self.cn = nn.Linear(1, self.ln.normalized_shape[0], bias=False)
        nn.init.zeros_(self.cn.weight)

    def trunk(self, x, role, mask, cond, typ):
        s = self.site if self.site is not None else self.site0.expand(x.shape[0])
        h = self.inp(x) + self.role(role)[None]
        p, sl = x[:, 1, 0], self.sl[typ] / 3
        z = torch.stack([p - x[:, 0, 4] * sl, p + x[:, 0, 18] * sl], -1) * (sl > 0)[:, None]
        add = self.nb(z)
        if CV['v'] is not None:
            add = add + self.cn(CV['v'][:, None].to(add.dtype))
        h = torch.cat([h[:, :1] + add[:, None], h[:, 1:]], 1)
        c = F.silu(self.cin(cond) + self.e_type(typ) + self.e_site(s))
        for blk in self.blocks:
            h = blk(h, c, mask)
        return self.ln(h[:, 0])


def cnt_from(sd, nsite, site0):
    from b1.b6core import site_stats
    n = CntLow(nsite, **T.SIZE['low'][T.COLS['K']['size']]).to(dev)
    miss = n.load_state_dict(sd, strict=False)
    assert set(miss.missing_keys) <= {'nb.weight', 'sl', 'cn.weight'} and not miss.unexpected_keys, miss
    if 'sl' not in sd:
        st = site_stats()
        for t, s in WT.items():
            n.sl[LI[t]] = st['sig_l'][str(SPL[s][1])]
    n.site0.fill_(site0)
    return n


def k_nets():
    o = {}
    for t in ('W3', 'W4', 'W5'):
        ck = torch.load(T.tag('K', 'low', 'K', 0) + f'_{t}.pt', map_location=dev, weights_only=False)
        o[t] = (ck['net'], ck['nsite'], ck['site0'])
    return o


# ------------------------------------------------------------------ count split
NF = 18


class CSNet(nn.Module):
    def __init__(self, nout, h=64):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(NF, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, nout))

    def forward(self, x):
        return self.f(x)


def cs_feat(ts, s, b, i, a, bq):
    """features of the count split after the W split s of parent i (rows b), children a, bq (B,)."""
    import math
    kp = SPL[s][1]
    Kp, kc = kp // 3, kp // 2
    Kc = kc // 3
    V = ts.hk[kp][..., 0]
    n = torch.div(ts.nh[b], kp, rounding_mode='floor')
    i = torch.as_tensor(i, device=V.device)
    i = i.expand(len(b)) if i.dim() == 0 else i
    z = lambda x: (x.float() - 5) / 3
    f = [z(a), z(bq), z(V[b, i]), cnt(ts, kp, b, i).float() / Kp]
    for d in (-2, -1, 1, 2):
        j = i + d
        ok = (j >= 0) & (j < n)
        f += [torch.where(ok, z(V[b, j.clamp(0, V.shape[1] - 1)]), torch.zeros_like(f[0])), ok.float()]
    f += [torch.where(i > 0, cnt(ts, kp, b, i - 1).float() / Kp, torch.zeros_like(f[0])),
          torch.where(i + 1 < n, cnt(ts, kp, b, i + 1).float() / Kp, torch.zeros_like(f[0])),
          torch.where(i > 0, cnt(ts, kc, b, 2 * i - 1).float() / Kc, torch.zeros_like(f[0])),
          (i % (24 // kp)).float() if kp < 24 else torch.zeros_like(f[0])]
    tc = (i * kp + kp // 2).clamp(max=ts.doyi.shape[1] - 1)
    an = 2 * math.pi * (ts.doyi[b, tc].double() * 24 + (tc % 24).double()) / (24 * 365.25)
    f += [torch.sin(an).float(), torch.cos(an).float()]
    return torch.stack(f, 1)


def cs_mask(s, cp, a, bq, use_feas):
    """allowed left-child counts (B, Kc + 1): sum consistent (always) and, if use_feas, both children feasible."""
    kp = SPL[s][1]
    Kc = kp // 6
    cl = torch.arange(Kc + 1, device=cp.device)[None].float()
    cp = cp.float()[:, None]
    ok = (cl <= cp) & (cp - cl <= Kc)
    if use_feas:
        ok = ok & feas(a.float()[:, None], cl, Kc) & feas(bq.float()[:, None], cp - cl, Kc)
    return ok
