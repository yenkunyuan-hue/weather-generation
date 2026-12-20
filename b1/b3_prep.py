"""B3 data: B2 prep + B3 tokens (top DCT budget, residual r, calm counts / calm tokens, A3 / theta3), bins (cached)."""
import os
import pickle

import numpy as np
import torch

from b1.b2_prep import load as load2
from b1.b3core import CYData, b3_real, cy_split, fit_bins3, SMALLN
from b1.prep import OUT


def cy_sample(seqs, n=200000, seed=0):
    """position fractions of random training intervals (N > SMALLN, feasible range > 1 point) for the CY bins."""
    D = CYData(seqs, 'cpu')
    g = torch.Generator().manual_seed(seed)
    b, a, L = D.rand(n, g)
    qf, cond, Np, Na, Ha, Hb = D.stats(b, a, L)
    lo, hi = (Np - Hb).clamp_min(0), torch.minimum(Np, Ha)
    ok = (hi > lo) & (Np > SMALLN)
    return ((Na - lo) / (hi - lo).clamp_min(1))[ok].numpy()


def load(cache=True):
    f = f'{OUT}/b3prep.pkl'
    if cache and os.path.exists(f):
        return pickle.load(open(f, 'rb'))
    d = load2()
    for q in d['tr'] + d['ho'] + list(d['ev'].values()):
        b3_real(q)
    d['bins3'] = fit_bins3(d['tr'], cy_sample(d['tr']))
    tmp = f'{f}.{os.getpid()}'
    pickle.dump(d, open(tmp, 'wb'))
    os.replace(tmp, f)
    return d
