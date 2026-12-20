"""Starting networks of the stages below the daily mean, trained from scratch on 2005-2018.
python -m windgen.train_start splits   all split networks at once -> weights/solar.pt (used as it is) and weights/start/{W3,W4,W5,A6}.pt
python -m windgen.train_start hourly   hourly network without the smooth line -> weights/start/hourly.pt
Next: train_wind (W3, W4, W5), train_hourly (A6 and the hourly network)."""
import json
import sys
import time

import numpy as np
import torch

from windgen.data import load
from windgen.hourly import HourlyNet
from windgen.inputs import GROUPS, TYPES, SplitNet, split_inputs
from windgen.segments import QUICK, SPLITS, WEIGHTS, children, out
from windgen.tokens import Bins
from windgen.training import HourlyData, SplitData, fit_hourly, split_loss, step

dev = 'cuda'


def start_inputs(ts, typ, b, i, M, con, amp_norm, drop=None):
    """as split_inputs; wind: with the share of low 3-h blocks under both children and the parents on both sides.
    (train_wind replaces these four numbers by n_L / 8.)"""
    x, role, mask, cond = split_inputs(ts, typ, b, i, M, con, amp_norm, drop)
    if typ[0] == 'W':
        kp = SPLITS[typ[1:]][0]
        last = i + 1 >= torch.div(ts.nh[b], kp, rounding_mode='floor')
        for k, (K, j) in enumerate((*children(typ[1:], i), (kp, i - 1), (kp, i + 1))):
            n, m = ts.low_count(K, b, j)
            x[:, 0, 5 + k] = torch.where((m > 0) & ~(last & (k == 3)), n / m.clamp_min(1).float(), torch.zeros_like(n))
    return x, role, mask, cond


def splits():
    D, con = load(), json.load(open(f'{WEIGHTS}/constants.json'))
    bins = {t: Bins(*b) for t, b in D['bins'].items()}
    torch.manual_seed(0)
    net = SplitNet().to(dev)
    tr, ho = (SplitData(D[k], D['norm'], bins, D['amp_norm'], con) for k in ('train', 'holdout'))
    torch.manual_seed(0)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=.01)
    gen, rng = torch.Generator(device=dev).manual_seed(1), np.random.default_rng(1)
    best, t0 = {}, time.time()

    @torch.no_grad()
    def check(it):
        net.eval()
        r = {}
        for t in TYPES:
            g = torch.Generator(device=dev).manual_seed(0)
            a, b, _ = split_loss(net, ho, t, start_inputs, sel=torch.randperm(len(ho.tokens[t][0]), device=dev, generator=g)[:4096])
            r[t] = float(a) + float(b)
        net.train()
        r = {g: float(np.mean([r[t] for t in v])) for g, v in GROUPS.items()}
        for g, v in r.items():
            if v < best.get(g, 1e9):
                best[g] = v
                torch.save(net.state_dict(), out('solar.pt' if g == 'K' else f'start/{g}.pt'))
        print('splits step', it, f'{time.time() - t0:.0f}s holdout', {g: round(v, 4) for g, v in r.items()}, flush=True)
    check(0)
    steps, every = (4, 2) if QUICK else (3300, 500)
    for it in range(1, steps + 1):
        loss = 0
        for t in [TYPES[k] for k in rng.integers(0, len(TYPES), 8)]:
            a, b, _ = split_loss(net, tr, t, start_inputs, 256, gen)
            loss = loss + (a + b) / 8
        step(opt, net.parameters(), loss)
        if it % every == 0 or it == steps:
            check(it)


def hourly():
    D, con = load(), json.load(open(f'{WEIGHTS}/constants.json'))
    torch.manual_seed(0)
    net = HourlyNet(line=False).to(dev)
    tr, ho = (HourlyData(D[k], D['norm'], D['amp_norm'], con['hour_sd']) for k in ('train', 'holdout'))
    fit_hourly('hourly', net, tr, ho, 2e-4, *((4, 2) if QUICK else (4000, 500)), 1000, out('start/hourly.pt'))


if __name__ == '__main__':
    dict(splits=splits, hourly=hourly)[sys.argv[1]]()
