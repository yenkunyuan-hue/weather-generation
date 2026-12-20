"""B22 rule U (no-switch constraint), user 2026-12-19 00:10.
A block whose low 3-h count is K (all low): every child mean generated below it < 4.47, down to the 3-h means; count 0 (all high): every
child mean >= 4.47; 0 < count < K: no mask. Levels: F (and the B21 '-e' columns): the day only (n_L); C24s-based: day (n_L), 12 h (c12),
6 h (c6) from the count splits. The status of a W split is taken from its parent's count (for C24s the day's status reaches 12 h / 6 h through
the count splits, which are sum-consistent and, under rule U, side-consistent).
Count-split side consistency (C24s): a child may take count K_child only if its mean < 4.47, 0 only if its mean >= 4.47 (only the constrained
side(s)); if nothing is left the split is unmasked and both children are stored as 'unconstrained' (count stored negative), counted per level.
A block whose count contradicts its mean (all low with mean >= 4.47, all high with mean < 4.47) gets no constraint (counted).
Token feasibility: the two child means of the token's value (2 p sigmoid(mu + sigma z)), the same function in training and sampling (feas_grid).
Columns (spec): C24s-u / C24s-uL / F-eL (sampling only), CU / CUw / FU / NU (trained with the rule), and C24s-e / F-e (B21) for trend rows.
No new inputs: the parent's count share is already in the W query slots 5-6 (C24s: c_parent / K_parent; F: n_L / 8) and in the count-split
features, i.e. 1 = all low, 0 = all high: the three-valued flag would duplicate it."""
import os

import torch

import b1.b20_lib as L
from b1.core import CALM, SPL

dev = 'cuda'
CFG = {'col': None, 'base': None, 'lv': 'all', 'side': 'both', 'ctx': 0, 'on': False}
STAT = {'dead': [0, 0, 0], 'uncon': {3: 0, 4: 0}, 'contra': 0, 'ndays': 0}
COLS = ('C24s-u', 'C24s-uL', 'F-eL', 'CU', 'CUw', 'FU', 'NU')


def spec(col):
    """-> base, levels ('day' | 'all'), sides ('both' | 'low'), ctx level, checkpoint, rule on."""
    from b1.prep import OUT
    b20 = lambda c: f'{OUT}/b20/m/{c}.pt'
    ck = os.environ.get('B22_CK')
    S = {'C24s': ('C24s', 'all', 'both', 0, b20('C24s'), False), 'F': ('F', 'day', 'both', 0, b20('F'), False),
         'C24s-u': ('C24s', 'all', 'both', 0, b20('C24s'), True), 'C24s-uL': ('C24s', 'all', 'low', 0, b20('C24s'), True),
         'F-eL': ('F', 'day', 'low', 0, b20('F'), True), 'F-e': ('F', 'day', 'both', 0, b20('F'), True),
         'C24s-e': ('C24s', 'day', 'both', 0, b20('C24s'), True),
         'CU': ('C24s', 'all', 'both', 0, ck or f'{OUT}/b22/m/CU.pt', True), 'CUw': ('C24s', 'all', 'both', 0, ck or f'{OUT}/b22/m/CUw.pt', True),
         'FU': ('F', 'day', 'both', 0, ck or f'{OUT}/b22/m/FU.pt', True), 'NU': ('C24s', 'all', 'both', 1, ck or f'{OUT}/b22/m/NU.pt', True)}
    return S[col]


def setup(col):
    base, lv, side, ctx, ck, on = spec(col)
    CFG.update(col=col, base=base, lv=lv, side=side, ctx=ctx, on=on)
    STAT.update(dead=[0, 0, 0], uncon={3: 0, 4: 0}, contra=0, ndays=0)
    L.RULE['col'] = base
    return ck


# ------------------------------------------------------------------ counts (negative = unconstrained)
_CNT = L.cnt


def cnt_abs(ts, K, b, idx):
    """b20_lib.cnt reading |store| (the sign only marks 'unconstrained')."""
    if K == 24 or not hasattr(ts, 'b20cs'):
        return _CNT(ts, K, b, idx)
    S = ts.b20cs[K]
    neg = S < 0
    if not neg.any():
        return _CNT(ts, K, b, idx)
    ts.b20cs[K] = S.abs()
    try:
        return _CNT(ts, K, b, idx)
    finally:
        ts.b20cs[K] = S


def uncon(ts, K, b, idx):
    if K == 24 or not hasattr(ts, 'b20cs'):
        return torch.zeros(len(b), dtype=torch.bool, device=b.device)
    S = ts.b20cs[K]
    idx = torch.as_tensor(idx, device=b.device)
    idx = idx.expand(len(b)) if idx.dim() == 0 else idx
    return S[b, idx.clamp(0, S.shape[1] - 1)] < 0


def status(ts, s, b, i, count=False):
    """(B,) +1 all-low parent, -1 all-high parent, 0 none, for the W split s of parent i (rows b)."""
    kp = SPL[s][1]
    Kp = kp // 3
    i = torch.as_tensor(i, device=b.device)
    i = i.expand(len(b)) if i.dim() == 0 else i
    if CFG['lv'] == 'day' or kp == 24:
        day = torch.div(i * kp, 24, rounding_mode='floor')
        c, K, m = L.cnt_c3(ts, 24, b, day), 8, ts.hk[24][b, day.clamp(max=ts.hk[24].shape[1] - 1), 0]
        un = torch.zeros_like(c, dtype=torch.bool)
    else:
        c, K, m = L.cnt(ts, kp, b, i), Kp, ts.hk[kp][b, i, 0]
        un = uncon(ts, kp, b, i)
    lo, hi = (c == K) & ~un, (c == 0) & ~un
    bad = (lo & (m >= CALM)) | (hi & (m < CALM))
    if count and s == 3:
        STAT['contra'] += int(bad.sum())
    st = lo.long() - hi.long()
    st = torch.where(bad, torch.zeros_like(st), st)
    if CFG['side'] == 'low':
        st = st.clamp_min(0)
    return st


def feas_grid(st, ag, bg):
    """st (B,), child means of every token ag, bg (B, T) -> bool feasible (B, T)."""
    lo, hi = (st == 1)[:, None], (st == -1)[:, None]
    return ~((lo & ((ag >= CALM) | (bg >= CALM))) | (hi & ((ag < CALM) | (bg < CALM))))


# ------------------------------------------------------------------ sampling hooks
def viol(G, s, i, kp, ka, ia, ag, bg):
    if not CFG['on']:
        return torch.zeros(ag.shape, dtype=torch.float64, device=ag.device)
    ts = G.ts
    st = status(ts, s, G.bb, i, count=True)
    if s == 3:
        STAT['ndays'] += int((st != 0).sum())
    v = (~feas_grid(st, ag, bg)).double()
    free = ~G.scal3[:, min(ia * (ka // 3), ts.c3.shape[1] - 1)]
    return v.masked_fill(free[:, None], 0.)


def cs_cons(s, cp, a, bq):
    """(B, Kc + 1) side consistency of the left count (and the right count cp - cl) with the child means."""
    kp = SPL[s][1]
    Kc = kp // 6
    cl = torch.arange(Kc + 1, device=cp.device)[None].float()
    cr = cp.float()[:, None] - cl
    a, bq = a.float()[:, None], bq.float()[:, None]
    lowside = ((cl < Kc) | (a < CALM)) & ((cr < Kc) | (bq < CALM))
    if CFG['side'] == 'low':
        return lowside
    return lowside & ((cl > 0) | (a >= CALM)) & ((cr > 0) | (bq >= CALM))


def count22(G, s, i, kp, a, b):
    """b20_gen.b20_count with rule U's side consistency."""
    import b1.b20_gen as BG
    col = L.RULE['col']
    if s == 5 or col == 'F' or s not in BG.CS:
        return
    ts = G.ts
    BG.ensure(ts)
    X = L.cs_feat(ts, s, G.bb, i, a, b)
    cp = L.cnt(ts, kp, G.bb, i)
    M = L.cs_mask(s, cp, a, b, False)
    no = ~M.any(1)
    if no.any():
        BG.STAT['csdead'] += int(no.sum())
        M[no] = L.cs_mask(s, cp[no], a[no], b[no], False)
    un = torch.zeros(len(cp), dtype=torch.bool, device=cp.device)
    if CFG['on'] and CFG['lv'] == 'all':
        M2 = M & cs_cons(s, cp, a, b)
        un = ~M2.any(1)
        inc = (i * kp) < ts.nh[G.bb]
        STAT['uncon'][s] += int((un & inc).sum())
        M = torch.where(un[:, None], M, M2)
        un = un | uncon(ts, kp, G.bb, i)
    with torch.no_grad():
        lg = BG.CS[s](X).masked_fill(~M, -1e9)
    cl = torch.multinomial(torch.softmax(lg.double(), -1), 1, generator=G.gen).squeeze(1).float()
    kc = kp // 2
    S = ts.b20cs[kc]
    if 2 * i + 1 < S.shape[1]:
        sg = torch.where(un, -1., 1.)
        S[:, 2 * i] = (cl + 1) * sg
        S[:, 2 * i + 1] = (cp.float() - cl + 1) * sg


def install(col):
    """generation hooks for column col (b20_gen machinery + rule U); -> checkpoint dict."""
    import b1.b20_gen as BG
    import b1.b21_lib as L21
    ckp = setup(col)
    ck = torch.load(ckp, map_location=dev, weights_only=False)
    if not hasattr(BG, '_lnets0'):
        BG._lnets0 = BG.lnets
    BG.lnets = BG._lnets0
    L21.CFG['ctx'] = CFG['ctx']
    L.cs_feat = L21.cs_feat21
    L.cnt = cnt_abs
    BG.b20_viol = viol
    BG.b20_count = count22
    BG.install(CFG['base'], None)
    L21.patch_build()
    BG.B9.StateMix.w_split4 = BG.make_w20()
    BG.CS.clear()
    for s in ck.get('levels', []):
        n = (L21.CSNet21 if CFG['ctx'] else L.CSNet)(SPL[s][1] // 6 + 1).to(dev)
        n.load_state_dict(ck[f'cs{s}'])
        BG.CS[s] = n.eval()
    if CFG['ctx']:
        BG.lnets = lambda c: {t: L21.ctx_from(c[t], c['nsite'], c['site0']).eval() for t in c['trained']}
    return ck


def dead_count(G):
    """dead ends by level (from the generator's mdead counters)."""
    return [int(G.mdead[s]) for s in (3, 4, 5)]
