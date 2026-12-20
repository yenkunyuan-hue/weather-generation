"""B18 V-G = V-W-1 + a new given quantity of the month block (user 2026-12-17: zero-initialised linear into the AdaLN condition):
S_b = root mean square over the block's days of the std of the day's eight 3-h means, of the SOURCE year (2005-2025 real data), log,
standardised with the training years' blocks. Carried in the last site-descriptor slot of the low network's condition vector (always 0
before; the new layer reads it and clears the slot, so cin sees exactly what it saw before), only for W3 / W4 / W5 / A6 tokens; the
block is the calendar block of the token's first hour. Condition dropout 0.2 on the CE batches. Importing this module installs the hooks.
python -m b1.b18_g          (normally through b1.b18_chain V-G)"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import b1.b9_low as B9L
import b1.core as CORE
from b1.b15core import BSEG
from b1.b16_w import NbLow
from b1.b3core import LI

SLOT = 19
DROP = .2
TYS = ('W3', 'W4', 'W5', 'A6')
HOURS = dict(W3=24, W4=12, W5=6, A6=6)
STATE = dict(train=False)
_SBZ = {}


def sbz():
    if not _SBZ:
        import b1.b15_gen as GEN
        Y_ = GEN.all_years()
        raw = {}
        for y, q in Y_.items():
            nd = q['ndays']
            m3 = np.asarray(q['v'][:nd * 24], float).reshape(nd, 8, 3).mean(-1)
            s = m3.std(-1)
            e = np.minimum(6 * BSEG, nd)
            raw[y] = np.log(np.array([np.sqrt((s[e[b]:e[b + 1]] ** 2).mean()) if e[b + 1] > e[b] else np.nan for b in range(12)]))
        tr = np.concatenate([raw[y] for y in raw if y <= 2018])
        mu, sd = np.nanmean(tr), np.nanstd(tr)
        _SBZ.update({y: np.nan_to_num((r - mu) / sd) for y, r in raw.items()})
    return _SBZ


_init = CORE.TState.__init__


def _tstate(self, seqs, st, dev, real=True):
    _init(self, seqs, st, dev, real)
    Z = sbz()
    Hm = self.doya.shape[1]
    blk = np.searchsorted(6 * BSEG, np.arange(367), side='right') - 1
    rows = []
    for k, q in enumerate(seqs):
        y = int(str(np.datetime64(q['t0'], 'Y'))) if 't0' in q else None
        z = Z.get(y, np.zeros(12))
        d = self.doyi[k].cpu().numpy()[:Hm] if hasattr(self, 'doyi') else np.arange(Hm) // 24
        rows.append(z[np.clip(blk[np.clip(d, 0, 366)], 0, 11)])
    self.sbh = torch.tensor(np.stack(rows), dtype=torch.float32, device=dev)


CORE.TState.__init__ = _tstate
_b6 = B9L.build6


def _build6(ts, typ, b, i, m, st, drop=None, a6=(0., 1.)):
    x, role, mask, cond = _b6(ts, typ, b, i, m, st, drop, a6)
    if typ in TYS and hasattr(ts, 'sbh'):
        h = (torch.as_tensor(i, device=cond.device) * HOURS[typ]).clamp(max=ts.sbh.shape[1] - 1)
        v = ts.sbh[b, h] if h.dim() else ts.sbh[b, int(h)]
        if STATE['train']:
            v = v * (torch.rand(len(v), device=v.device) >= DROP)
        cond = cond.clone()
        cond[:, SLOT] = v
    return x, role, mask, cond


B9L.build6 = _build6


class GNet(NbLow):
    def __init__(self, nsite, **k):
        super().__init__(nsite, **k)
        d = self.ln.normalized_shape[0]
        self.gs = nn.Linear(1, d)
        nn.init.zeros_(self.gs.weight), nn.init.zeros_(self.gs.bias)

    def trunk(self, x, role, mask, cond, typ):
        sb = cond[:, SLOT:SLOT + 1]
        cond = torch.cat([cond[:, :SLOT], torch.zeros_like(sb), cond[:, SLOT + 1:]], 1)
        s = self.site if self.site is not None else self.site0.expand(x.shape[0])
        h = self.inp(x) + self.role(role)[None]
        p, sl = x[:, 1, 0], self.sl[typ] / 3
        z = torch.stack([p - x[:, 0, 4] * sl, p + x[:, 0, 18] * sl], -1) * (sl > 0)[:, None]
        h = torch.cat([h[:, :1] + self.nb(z)[:, None], h[:, 1:]], 1)
        c = F.silu(self.cin(cond) + self.e_type(typ) + self.e_site(s) + self.gs(sb))
        for blk in self.blocks:
            h = blk(h, c, mask)
        return self.ln(h[:, 0])


def g_from(sd, nsite, site0, dev='cuda'):
    import b1.b13_train as T
    n = GNet(nsite, **T.SIZE['low'][T.COLS['K']['size']]).to(dev)
    miss = n.load_state_dict(sd, strict=False)
    assert set(miss.missing_keys) <= {'nb.weight', 'sl', 'gs.weight', 'gs.bias'} and not miss.unexpected_keys, miss
    if 'sl' not in sd:
        ref = __import__('b1.b16_w', fromlist=['nb_from']).nb_from(sd if 'gs.weight' not in sd else {k: v for k, v in sd.items() if not k.startswith('gs.')}, nsite, site0)
        n.sl.copy_(ref.sl)
    n.site0.fill_(site0)
    return n


def start():
    import b1.b13_train as T
    o = {}
    for t in TYS:
        ck = torch.load(T.tag('K', 'low', 'K', 0) + f'_{t}.pt', map_location='cuda', weights_only=False)
        o[t] = g_from(ck['net'], ck['nsite'], ck['site0'])
    return nn.ModuleDict(o)


def main(col='V-G'):
    import b1.b18_w as W
    W.SPEC[col] = 1.
    W.START = start
    W.HOOK.update(ce_on=lambda: STATE.update(train=True), ce_off=lambda: STATE.update(train=False))
    W.main(col)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'V-G')
