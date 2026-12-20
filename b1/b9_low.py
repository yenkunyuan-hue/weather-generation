"""B9 section 7: the B6 lower network (W3 / W4 / W5 residual z tokens around M's mu, sigma) retrained from scratch with the
state as extra input. Structure and training settings are those of b6_train (same AR6, same steps budget / checkpointing /
auto selection); the only change is 4 numbers in unused query slots 5..8 of the W tokens:
  share of low 3 h segments under child a, under child b, under the previous and the next parent (same level as the parent).
Training uses the real states c = 1{3 h mean < CALM}. Generation passes the sampled states (ts.c3).
python -m b1.b9_low   -> b1/out/b9low/b6_low_{G}_best.pt, b6_sel.json, b6_hist.pkl, b6_low_log.json
"""
import os

import torch

import b1.b6_train as T6
from b1.b3core import children
from b1.b6core import WT, build6
from b1.core import CALM, SPL
from b1.prep import OUT

ODIR = f'{OUT}/b9low'


def set_c3(ts, c3=None):
    """c3 (B, n3) float state; default: real states from ts.hk[3]."""
    if c3 is None:
        c3 = (ts.hk[3][..., 0] < CALM).float()
    ts.c3 = c3
    ts.c3cs = torch.cat([torch.zeros(c3.shape[0], 1, device=c3.device), c3.cumsum(1)], 1)
    return ts


def lowfrac(ts, K, b, idx):
    """share of low 3 h segments under segment idx of level K (0 outside the series)."""
    m = K // 3
    n3 = ts.c3.shape[1]
    a = (idx * m).clamp(0, n3)
    e = ((idx + 1) * m).clamp(0, n3)
    s = ts.c3cs[b, e] - ts.c3cs[b, a]
    ok = (idx >= 0) & (e > a)
    return torch.where(ok, s / (e - a).clamp_min(1).float(), torch.zeros_like(s))


def build9(ts, typ, b, i, m, st, drop=None, a6=(0., 1.)):
    x, role, mask, cond = build6(ts, typ, b, i, m, st, drop, a6)
    if typ in WT and hasattr(ts, 'c3'):
        s = WT[typ]
        kp, ka = SPL[s][1], SPL[s][2]
        (_, ia), (_, ib) = children(s, i)
        npar = torch.div(ts.nh[b], kp, rounding_mode='floor')
        q = x[:, 0]
        q[:, 5] = lowfrac(ts, ka, b, ia)
        q[:, 6] = lowfrac(ts, ka, b, ib)
        q[:, 7] = lowfrac(ts, kp, b, i - 1)
        q[:, 8] = torch.where(i + 1 < npar, lowfrac(ts, kp, b, i + 1), torch.zeros_like(q[:, 8]))
    return x, role, mask, cond


def main():
    os.makedirs(ODIR, exist_ok=True)
    st0 = T6.state

    def state9(seqs, st, var):
        return set_c3(st0(seqs, st, var))

    T6.state = state9
    T6.build6 = build9
    T6.OUT = ODIR
    T6.main()


if __name__ == '__main__':
    main()
