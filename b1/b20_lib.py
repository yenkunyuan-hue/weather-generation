"""Column F: what the wind splits W3 / W4 / W5 know about calm: only n_L, the day's number of low 3-h blocks (mean < 4.47 m/s).
n_L / 8 is put into query slots 5-8 and into one extra zero-initialised input; the positions of the low blocks are never an input.
In training n_L is counted from the real 3-h means, in generation it comes from the state layer."""
import torch
import torch.nn as nn
import torch.nn.functional as F

import b1.b13_train as T
from b1.b3core import LI
from b1.b6core import WT, build6
from b1.core import SPL

dev = 'cuda'
CV = {'v': None}                                 # extra input of the query token: n_L / 8 (W3-W5) or the line's own variation A_I (amplitude)


def cnt_c3(ts, K, b, idx):
    """low 3-h blocks of block idx (level K hours) from ts.c3 (real states in training, the state layer's pattern in generation)."""
    m = K // 3
    n3 = ts.c3.shape[1]
    idx = torch.as_tensor(idx, device=ts.c3.device).expand(len(b)) if not torch.is_tensor(idx) or idx.dim() == 0 else idx
    a, e = (idx * m).clamp(0, n3), ((idx + 1) * m).clamp(0, n3)
    return torch.where(idx >= 0, ts.c3cs[b, e] - ts.c3cs[b, a], torch.zeros_like(a, dtype=ts.c3cs.dtype))


def build_f(ts, typ, b, i, m, st, drop=None, a6=(0., 1.)):
    """tokens of a W split with n_L / 8 filled in (also sets CV)."""
    x, role, mask, cond = build6(ts, typ, b, i, m, st, drop, a6)
    day = torch.div(torch.as_tensor(i, device=x.device) * SPL[WT[typ]][1], 24, rounding_mode='floor')
    sh = cnt_c3(ts, 24, b, day if day.dim() else day.expand(len(b))) / 8
    x[:, 0, 5:9] = sh[:, None]
    CV['v'] = sh.float()
    return x, role, mask, cond


# ------------------------------------------------------------------ nets
class NbLow(T.SiteLow):
    """SiteLow + a zero-initialised linear input: (mean - 5) / 3 of the previous and the next parent."""

    def __init__(self, nsite, **k):
        super().__init__(nsite, **k)
        self.nb = nn.Linear(2, self.ln.normalized_shape[0], bias=False)
        nn.init.zeros_(self.nb.weight)
        self.register_buffer('sl', torch.zeros(len(LI)))

    def trunk(self, x, role, mask, cond, typ):
        s = self.site if self.site is not None else self.site0.expand(x.shape[0])
        h = self.inp(x) + self.role(role)[None]
        p, sl = x[:, 1, 0], self.sl[typ] / 3
        z = torch.stack([p - x[:, 0, 4] * sl, p + x[:, 0, 18] * sl], -1) * (sl > 0)[:, None]        # query slots 4, 18: (p - pL) / sl, (pR - p) / sl
        h = torch.cat([h[:, :1] + self.nb(z)[:, None], h[:, 1:]], 1)
        c = F.silu(self.cin(cond) + self.e_type(typ) + self.e_site(s))
        for blk in self.blocks:
            h = blk(h, c, mask)
        return self.ln(h[:, 0])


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
