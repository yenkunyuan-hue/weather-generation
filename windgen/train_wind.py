"""W3, W4, W5: fine-tuning of the starting networks with n_L, the day's number of low 3-h blocks, as the only calm input (cross-entropy only).
python -m windgen.train_wind   -> weights/wind.pt; the step with the lowest sum of the three 2019-2020 losses is kept."""
import json
import time

import torch

from windgen.data import load
from windgen.inputs import split_net, wind_inputs
from windgen.segments import QUICK, WEIGHTS, out
from windgen.tokens import Bins
from windgen.training import SplitData, split_loss, split_loss_all, step

dev = 'cuda'


def main():
    D, con, t0 = load(), json.load(open(f'{WEIGHTS}/constants.json')), time.time()
    torch.manual_seed(0)
    nets = {t: split_net(torch.load(f'{WEIGHTS}/start/{t}.pt', map_location=dev), True) for t in ('W3', 'W4', 'W5')}
    bins = {t: Bins(*b) for t, b in D['bins'].items()}
    tr, ho = (SplitData(D[k], D['norm'], bins, D['amp_norm'], con) for k in ('train', 'holdout'))
    ps = [p for n in nets.values() for p in n.parameters()]
    opt = torch.optim.AdamW(ps, lr=1e-4, weight_decay=.01)
    gen, best = torch.Generator(device=dev).manual_seed(1), 1e9

    def check(it):
        r = {t: split_loss_all(n, ho, t, wind_inputs) for t, n in nets.items()}
        s = sum(r.values())
        print('wind step', it, f'{time.time() - t0:.0f}s holdout', r, 'total', s, flush=True)
        if s < best:
            torch.save({t: n.state_dict() for t, n in nets.items()}, out('wind.pt'))
        return min(s, best)
    best = check(0)
    for it in range(1, (8 if QUICK else 6000) + 1):
        loss = 0.
        for t, n in nets.items():
            a, b, _ = split_loss(n, tr, t, wind_inputs, 64 if QUICK else 256, gen)
            loss = loss + (a + b) / 3
        step(opt, ps, loss)
        if it % (4 if QUICK else 250 if it <= 2000 else 500) == 0:
            best = check(it)


if __name__ == '__main__':
    main()
