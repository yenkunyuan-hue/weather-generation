"""Conditions and targets of the hourly diffusion net, with the 6-h amplitude as a channel."""

import numpy as np
import torch

from b1.b2core import A6_EPS, TState2
from b1.core import TState
from b1.df import hourly_cond, targets

dev = 'cuda'
CROP, STEPS = 288, 2000


def a6_channel(A6, a6, H):
    """A6 (B, N6h) -> (B, 1, H)."""
    return ((torch.log(A6 + A6_EPS) - a6[0]) / a6[1]).repeat_interleave(6, 1)[:, None, :H]


def cond2(ts, a6, cs):
    H = cs.shape[1]
    c = hourly_cond(ts.hk, ts.doya[:, :H], ts.hoda[:, :H], ts.knob, cs)
    return torch.cat([c, a6_channel(ts.A6, a6, H)], 1)


def tensors(seqs, st, a6):
    ts = TState2(TState(seqs, st, dev), seqs, dev)
    Hm = ts.doya.shape[1]
    cs = torch.tensor(np.stack([np.pad(q['cs'], (0, Hm - q['H'])) for q in seqs]), dtype=torch.float32, device=dev)
    cond = cond2(ts, a6, cs)
    xs = []
    for q in seqs:
        h = q['h']
        dd, dk = targets(q['v'], q['ghi'], q['cs'], h[3]['V'], h[3]['E'], h[3]['Ecs'])
        xs.append(np.pad(np.stack([dd, dk]), ((0, 0), (0, Hm - q['H']))))
    return torch.tensor(np.stack(xs), dtype=torch.float32, device=dev), cond, cs, ts.nh
