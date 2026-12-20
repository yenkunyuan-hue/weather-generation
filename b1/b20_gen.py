"""B20 generation hooks: StateMix.w_split4 with the column's mask (b20_lib) and the count split after W3 / W4.
  F / C24s : no state mask, no feasibility mask (children >= 0 by construction)
  C24 / C12: W3 / W4 tokens allowed if some feasible count split of the children exists (4.47 rule), W5 by the parent's c6
  C12      : W3 exactly as S1 (pattern input, S1's mask); its 12-h counts are the pattern's
The source of b9_gen.StateMix.w_split4 is reused with two textual replacements (the mask block, and the count split after the children are set).
Count stores ts.b20cs[12], ts.b20cs[6] (count + 1, 0 = unknown). In R-tail they live in the attempt's A (keys cs12 / cs6, redrawn with W3 / W4)."""
import inspect
import sys

import torch

import b1.b20_lib as L
import b1.b9_gen as B9
from b1.b3core import NB
from b1.core import CALM

dev = 'cuda'
CS = {}
STAT = {'csdead': 0, 'feat': {3: [], 4: []}}
_ORIG = B9.StateMix.w_split4


def ensure(ts):
    if not hasattr(ts, 'b20cs'):
        B = ts.hk[3].shape[0]
        ts.b20cs = {12: torch.zeros(B, ts.hk[12].shape[1], device=dev), 6: torch.zeros(B, ts.hk[6].shape[1], device=dev)}


def b20_viol(G, s, i, kp, ka, ia, ag, bg):
    col = L.RULE['col']
    if not L.masked(col):
        return torch.zeros(ag.shape, dtype=torch.float64, device=dev)
    ts = G.ts
    ensure(ts)
    Kc = ka // 3
    cp = L.cnt(ts, kp, G.bb, i).float()[:, None]
    if s < 5:
        la, ua = L.bounds(ag.float(), Kc)
        lb, ub = L.bounds(bg.float(), Kc)
        ok = (la + lb <= cp) & (cp <= ua + ub)
    else:
        ok = ((ag < CALM).float() + (bg < CALM).float()) == cp
    viol = (~ok).double()
    free = ~G.scal3[:, min(ia * (ka // 3), ts.c3.shape[1] - 1)]
    return viol.masked_fill(free[:, None], 0.)


def b20_count(G, s, i, kp, a, b):
    col = L.RULE['col']
    if s == 5 or col == 'F' or s not in CS:
        return
    ts = G.ts
    ensure(ts)
    X = L.cs_feat(ts, s, G.bb, i, a, b)
    cp = L.cnt(ts, kp, G.bb, i)
    M = L.cs_mask(s, cp, a, b, L.masked(col))
    no = ~M.any(1)
    if no.any():
        STAT['csdead'] += int(no.sum())
        M[no] = L.cs_mask(s, cp[no], a[no], b[no], False)
    with torch.no_grad():
        lg = CS[s](X).masked_fill(~M, -1e9)
    cl = torch.multinomial(torch.softmax(lg.double(), -1), 1, generator=G.gen).squeeze(1).float()
    kc = kp // 2
    S = ts.b20cs[kc]
    if 2 * i + 1 < S.shape[1]:
        S[:, 2 * i] = cl + 1
        S[:, 2 * i + 1] = cp.float() - cl + 1
    if len(STAT['feat'][s]) < 400:
        STAT['feat'][s].append(X[:, :4].detach().cpu())


def make_w20():
    src = inspect.getsource(_ORIG)
    import textwrap
    src = textwrap.dedent(src)
    a = src.index("    if s == 3 and os.environ.get('B9_EXACT') == '2':")
    e = src.index("    valid = viol <= 0")
    src = src[:a] + "    viol = _b20_viol(self, s, i, kp, ka, ia, ag, bg)\n" + src[e:]
    k = "    ts.hk[ka][:, ia, 3] = ts.hk[kb][:, ib, 3] = (f_ - .5).abs()\n"
    assert src.count(k) == 1
    src = src.replace(k, k + "    _b20_count(self, s, i, kp, a, b)\n")
    src = src.replace('def w_split4(self, s, i):', 'def w_split4_b20(self, s, i):')
    ns = dict(B9.__dict__)
    ns.update(_b20_viol=b20_viol, _b20_count=b20_count)
    exec(compile(src, '<b20_w_split4>', 'exec'), ns)
    f = ns['w_split4_b20']

    def w20(self, s, i):
        if L.RULE['col'] == 'C12' and s == 3:
            return _ORIG(self, s, i)
        return f(self, s, i)
    return w20


def install(col, ck=None):
    """col None: S1 as is. ck: checkpoint dict of b20_w (W nets + count splits)."""
    L.RULE['col'] = col
    L.patch_build()
    B9.StateMix.w_split4 = make_w20() if col else _ORIG
    CS.clear()
    if col and ck is not None:
        for s in ck.get('levels', []):
            n = L.CSNet(L.SPL[s][1] // 6 + 1).to(dev)
            n.load_state_dict(ck[f'cs{s}'])
            CS[s] = n.eval()


def lnets(ck):
    return {t: L.cnt_from(ck[t], ck['nsite'], ck['site0']).eval() for t in ck['trained']}


def patch_mods(G13, ck):
    Mods = G13.Mods

    class M20(Mods):
        def __init__(self, set_):
            super().__init__(set_)
            if ck is not None:
                self.lnets.update(lnets(ck))
    G13.Mods = M20


if __name__ == '__main__':
    print('b20_gen: hooks only', sys.argv)
