"""Training helpers of the token nets: teacher-forced state, token index, two-step cross-entropy."""
import os

import numpy as np
import torch
import torch.nn.functional as F

from b1.b3core import TState3, targets_np
from b1.core import TState

dev = os.environ.get('B1_DEV', 'cuda')


def state(seqs, st, var):
    ts = TState3(TState(seqs, st, dev), seqs, dev)
    ts.calm_on = var == 'B3c'
    return ts


def cat_index(seqs, bins, types):
    out = {}
    for t in types:
        if t == 'CY':
            continue
        bb, ii, cc, ff = [], [], [], []
        for b, q in enumerate(seqs):
            d = q['b3']['tok'][t]
            i = np.nonzero(d['ok'])[0]
            c, f = targets_np(bins, t, d, i)
            bb.append(np.full(len(i), b)), ii.append(i), cc.append(c), ff.append(f)
        T = lambda z: torch.tensor(np.concatenate(z), dtype=torch.long, device=dev)
        out[t] = (T(bb), T(ii), T(cc), T(ff))
    return out


def ce(lc, lf, c, f):
    a = F.cross_entropy(lc, c)
    m = f >= 0
    b = F.cross_entropy(lf[m], f[m]) if m.any() else torch.zeros((), device=lc.device)
    return a, b, int(m.sum())
