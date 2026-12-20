"""B21 shared pieces (user 2026-12-18 22:10), on top of B20's C24s / F.
Columns: C24s-e, F-e (B20 checkpoints + two-end constraint, inference only); N1, N2 (C24s + neighbour-day context, fine-tuned);
N1-e, N2-e (N1 / N2 + two-end constraint).
Two-end constraint (sampling only): a day with n_L = 8 (and md < 4.47): every W3 / W4 / W5 child < 4.47; n_L = 0 (and md >= 4.47): every
child >= 4.47. Other days: no mask. A day with n_L = 8 and md >= 4.47 (or n_L = 0 and md < 4.47) gets no constraint (counted).
Neighbour-day context (only what is not seen yet; zero-init Linear on the query token / zero-init columns of the count-split MLP):
  vector, for k in (-2, -1, +1, +2): [n_L(d+k) / 8, log(md(d+k) / 4.47), missing(d+k)]   (missing: outside the series, values 0)
  already seen in C24s: md(d +- 1, +- 2) by every W net (the 1-d coarse tokens); n_L(d +- 1) by W3 (slots 7 / 8);
  count split 1 d -> 12 h: md(d +- 2), n_L(d +- 1), the previous day's last c12, position; 12 h -> 6 h: 12-h neighbours, the previous c6.
  added   N1: W4 / W5 n_L(d +- 1) + missing; cs 12 h -> 6 h: n_L, log md, missing at d +- 1; W3 and cs 1 d -> 12 h: nothing
          N2: N1 + the same at d +- 2 for W4 / W5 / cs 12 h -> 6 h, and n_L(d +- 2) + missing for W3 and cs 1 d -> 12 h"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import b1.b13_train as T
import b1.b20_lib as L
from b1.core import CALM, SPL

dev = 'cuda'
OFF = (-2, -1, 1, 2)
NCX = 12
CFG = {'col': None, 'base': None, 'end': False, 'ctx': 0}
CX = {'v': None}
STAT = {'end_bad': 0, 'end_days': 0}
COLS = ('C24s-e', 'F-e', 'N1', 'N2', 'N1-e', 'N2-e')


def spec(col):
    """-> base column (b20_lib rule), two-end flag, context level, checkpoint path."""
    from b1.prep import OUT
    end = col.endswith('-e')
    b = col[:-2] if end else col
    if b in ('C24s', 'F'):
        return b, end, 0, f'{OUT}/b20/m/{b}.pt'
    import os
    return 'C24s', end, int(b[1]), os.environ.get('B21_CK') or f'{OUT}/b21/m/{b}.pt'


def setup(col):
    base, end, ctx, ck = spec(col)
    CFG.update(col=col, base=base, end=end, ctx=ctx)
    STAT.update(end_bad=0, end_days=0)
    L.RULE['col'] = base
    return ck


# ------------------------------------------------------------------ context
def _mask(kind, lvl):
    """(12,) 0/1 selection of the context vector for a W type ('W3' ..) or count split ('cs3', 'cs4')."""
    m = torch.zeros(NCX)
    if lvl == 0:
        return m
    for j, k in enumerate(OFF):
        if abs(k) > lvl:
            continue
        a = 3 * j
        if kind in ('W4', 'W5'):
            m[a], m[a + 2] = 1, 1
        elif kind == 'cs4':
            m[a:a + 3] = 1
        elif kind in ('W3', 'cs3') and abs(k) == 2:
            m[a], m[a + 2] = 1, 1
    return m


def ctx_vec(ts, kind, b, day):
    """(B, 12) context of day `day` (B,) for rows b, selected for kind at the configured level."""
    lvl = CFG['ctx']
    nd = torch.div(ts.nh[b], 24, rounding_mode='floor')
    V = ts.hk[24][..., 0]
    out = []
    for k in OFF:
        j = day + k
        ok = (j >= 0) & (j < nd)
        jj = j.clamp(0, V.shape[1] - 1)
        nl = torch.where(ok, L.cnt_c3(ts, 24, b, jj).float() / 8, torch.zeros_like(day, dtype=torch.float32))
        lm = torch.where(ok, torch.log(V[b, jj].float().clamp_min(.05) / CALM), torch.zeros_like(nl))
        out += [nl, lm, (~ok).float()]
    return torch.stack(out, 1) * _mask(kind, lvl).to(day.device)[None]


def patch_build():
    """b20_lib.patch_build plus the context vector CX for W tokens (CFG['ctx'] > 0)."""
    import b1.b9_gen as B9
    import b1.b9_low as BL
    L.patch_build()
    b20 = BL.build9

    def build21(ts, typ, b, i, m, st, drop=None, a6=(0., 1.)):
        out = b20(ts, typ, b, i, m, st, drop, a6)
        CX['v'] = None
        if CFG['ctx'] and typ in ('W3', 'W4', 'W5'):
            kp = SPL[int(typ[1])][1]
            ii = torch.as_tensor(i, device=b.device)
            ii = ii.expand(len(b)) if ii.dim() == 0 else ii
            CX['v'] = ctx_vec(ts, typ, b, torch.div(ii * kp, 24, rounding_mode='floor'))
        return out
    BL.build9 = build21
    B9.build9 = build21


class CtxLow(L.CntLow):
    """CntLow + zero-init Linear(12, d) of CX on the query token."""

    def __init__(self, nsite, **k):
        super().__init__(nsite, **k)
        self.cx = nn.Linear(NCX, self.ln.normalized_shape[0], bias=False)
        nn.init.zeros_(self.cx.weight)

    def trunk(self, x, role, mask, cond, typ):
        if CX['v'] is None:
            return super().trunk(x, role, mask, cond, typ)
        s = self.site if self.site is not None else self.site0.expand(x.shape[0])
        h = self.inp(x) + self.role(role)[None]
        p, sl = x[:, 1, 0], self.sl[typ] / 3
        z = torch.stack([p - x[:, 0, 4] * sl, p + x[:, 0, 18] * sl], -1) * (sl > 0)[:, None]
        add = self.nb(z) + self.cx(CX['v'].to(h.dtype))
        if L.CV['v'] is not None:
            add = add + self.cn(L.CV['v'][:, None].to(add.dtype))
        h = torch.cat([h[:, :1] + add[:, None], h[:, 1:]], 1)
        c = F.silu(self.cin(cond) + self.e_type(typ) + self.e_site(s))
        for blk in self.blocks:
            h = blk(h, c, mask)
        return self.ln(h[:, 0])


def ctx_from(sd, nsite, site0):
    n = CtxLow(nsite, **T.SIZE['low'][T.COLS['K']['size']]).to(dev)
    miss = n.load_state_dict(sd, strict=False)
    assert set(miss.missing_keys) <= {'cx.weight'} and not miss.unexpected_keys, miss
    n.site0.fill_(site0)
    return n


NF0 = L.NF


class CSNet21(nn.Module):
    """B20 count-split MLP with 12 more input columns (zero-init)."""

    def __init__(self, nout, h=64):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(NF0 + NCX, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, nout))
        with torch.no_grad():
            self.f[0].weight[:, NF0:] = 0

    def forward(self, x):
        return self.f(x)

    def load_b20(self, sd):
        sd = dict(sd)
        w = sd['f.0.weight']
        sd['f.0.weight'] = torch.cat([w, torch.zeros(w.shape[0], NCX, device=w.device, dtype=w.dtype)], 1)
        self.load_state_dict(sd)


_CSF = L.cs_feat


def cs_feat21(ts, s, b, i, a, bq):
    X = _CSF(ts, s, b, i, a, bq)
    if not CFG['ctx']:
        return X
    kp = SPL[s][1]
    i = torch.as_tensor(i, device=X.device)
    i = i.expand(len(b)) if i.dim() == 0 else i
    return torch.cat([X, ctx_vec(ts, f'cs{s}', b, torch.div(i * kp, 24, rounding_mode='floor'))], 1)


# ------------------------------------------------------------------ two-end constraint
def end_viol(G, s, i, kp, ka, ia, ag, bg):
    """(B, NB*NB) violations of the two-end constraint (0 where not applied)."""
    ts = G.ts
    day = (ia * ka) // 24
    nl = L.cnt_c3(ts, 24, G.bb, torch.full((G.B,), day, device=ag.device))
    md = ts.hk[24][:, min(day, ts.hk[24].shape[1] - 1), 0]
    e8, e0 = nl == 8, nl == 0
    bad = (e8 & (md >= CALM)) | (e0 & (md < CALM))
    if s == 3:
        inc = day < ts.nh[G.bb] // 24
        STAT['end_bad'] += int((bad & inc).sum())
        STAT['end_days'] += int(((e8 | e0) & inc).sum())
    e8, e0 = e8 & ~bad, e0 & ~bad
    v = (e8[:, None] & ((ag >= CALM) | (bg >= CALM))) | (e0[:, None] & ((ag < CALM) | (bg < CALM)))
    free = ~G.scal3[:, min(ia * (ka // 3), ts.c3.shape[1] - 1)]
    return v.double().masked_fill(free[:, None], 0.)


def install(col):
    """everything for generation with column col: b20_gen hooks (+ two-end, + context) and the checkpoint. -> ck dict."""
    import b1.b20_gen as BG
    ckp = setup(col)
    ck = torch.load(ckp, map_location=dev, weights_only=False)
    L.cs_feat = cs_feat21
    v20 = BG.b20_viol

    def viol21(G, s, i, kp, ka, ia, ag, bg):
        v = v20(G, s, i, kp, ka, ia, ag, bg)
        if CFG['end']:
            v = v + end_viol(G, s, i, kp, ka, ia, ag, bg)
        return v
    BG.b20_viol = viol21
    BG.install(CFG['base'], None)
    patch_build()
    BG.B9.StateMix.w_split4 = BG.make_w20()                  # rebuilt so it picks up viol21
    BG.CS.clear()
    for s in ck.get('levels', []):
        if CFG['ctx']:
            n = CSNet21(SPL[s][1] // 6 + 1).to(dev)
            n.load_state_dict(ck[f'cs{s}'])
        else:
            n = L.CSNet(SPL[s][1] // 6 + 1).to(dev)
            n.load_state_dict(ck[f'cs{s}'])
        BG.CS[s] = n.eval()
    if CFG['ctx']:
        BG.lnets = lambda c: {t: ctx_from(c[t], c['nsite'], c['site0']).eval() for t in c['trained']}
    return ck
