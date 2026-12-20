"""The last stage, 3 h -> 1 h: fine-tuning of the starting networks to what is left around the smooth line.
python -m windgen.train_hourly residual    hourly network: from the deviation v / V3 to the residual r  -> weights/start/residual.pt
python -m windgen.train_hourly amplitude   A_r = RMS of r over 6 h, given that of the line              -> weights/amplitude.pt
python -m windgen.train_hourly final       hourly network once more, now with A_r as its amplitude input -> weights/hourly.pt"""
import json
import sys
import time

import numpy as np
import torch

from windgen.data import load
from windgen.hourly import NCOND, HourlyNet, interp_means, line_channel, log_norm, relative_line
from windgen.inputs import AMP_EPS, split_inputs, split_net
from windgen.segments import QUICK, WEIGHTS, out
from windgen.tokens import Bins
from windgen.training import HourlyData, SplitData, fit_hourly, split_loss, split_loss_all, step

dev = 'cuda'


def amplitudes(v, V3):
    """hourly wind and its 3-h means -> A_r, A_I: RMS over 6 h of the residual and of the line."""
    V, v = np.repeat(np.asarray(V3, np.float64), 3), np.asarray(v, np.float64)
    g = relative_line(interp_means(V[::3]), V)
    d = np.where(V > 0, v / np.where(V > 0, V, 1) - 1, 0.)
    rms = lambda x: np.sqrt((x.reshape(-1, 6) ** 2).mean(1))
    return rms(d - g), rms(g)


def amplitude():
    D, con, t0 = load(), json.load(open(f'{WEIGHTS}/constants.json')), time.time()
    runs, line = {}, {}
    for k in ('train', 'holdout'):
        A = [amplitudes(q['v'], q['h'][3]['V']) for q in D[k]]
        runs[k] = [dict(q, amp=a, tok=dict(q['tok'], A6=dict(x=a, ok=np.ones(len(a), bool)))) for q, (a, _) in zip(D[k], A)]
        line[k] = [i for _, i in A]
    norm = lambda x: (float(np.log(x + AMP_EPS).mean()), float(np.log(x + AMP_EPS).std()))
    ar = np.concatenate([q['amp'] for q in runs['train']])
    amp_norm, line_norm, b = norm(ar), norm(np.concatenate(line['train'])), Bins.fit(ar)
    bins = dict({t: Bins(*x) for t, x in D['bins'].items()}, A6=b)
    S = {}
    for k in runs:
        s = S[k] = SplitData(runs[k], D['norm'], bins, amp_norm, con)
        n = s.ts.A6.shape[1]
        s.ts.line = torch.tensor(np.stack([np.pad(log_norm(x, line_norm), (0, n - len(x))) for x in line[k]]), dtype=torch.float32, device=dev)
    inputs = lambda ts, typ, b, i, *a: (*split_inputs(ts, typ, b, i, *a), ts.line[b, i])
    net = split_net(torch.load(f'{WEIGHTS}/start/A6.pt', map_location=dev), True)
    ps = list(net.parameters())
    opt = torch.optim.AdamW(ps, lr=1e-4, weight_decay=.01)
    gen = torch.Generator(device=dev).manual_seed(1)
    torch.manual_seed(0)
    check = lambda it: print('amplitude step', it, f'{time.time() - t0:.0f}s holdout', split_loss_all(net, S['holdout'], 'A6', inputs), flush=True)
    check(0)
    net.train()
    steps = 8 if QUICK else 1000
    for it in range(1, steps + 1):
        a, f, _ = split_loss(net, S['train'], 'A6', inputs, 256, gen)
        step(opt, ps, a + f)
        if it % (steps // 2) == 0:
            check(it)
    torch.save(dict(net=net.state_dict(), bins=(b.e, b.fe), amp_norm=amp_norm, line_norm=line_norm), out('amplitude.pt'))


def residual_data(D, con, amp_norm=None):
    """training and holdout data with target r instead of the whole deviation, and the line as one more condition.
    amp_norm: use A_r as amplitude input (None: the amplitude of the whole deviation)."""
    o = []
    for k in ('train', 'holdout'):
        S = HourlyData(D[k], D['norm'], D['amp_norm'], con['hour_sd'])
        x, c = S.x.numpy().astype(np.float64), S.c.numpy()
        fc = np.full((len(x), 1, x.shape[-1]), line_channel(5.), np.float32)
        for i, n in enumerate(S.nh.tolist()):
            V = 3 * c[i, 12, :n].astype(np.float64) + 5                  # 3-h means, repeated to hours
            f = interp_means(V[::3])
            x[i, 0, :n] -= relative_line(f, V)
            fc[i, 0, :n] = line_channel(f)
        S.x, S.c = torch.tensor(x, dtype=torch.float32), torch.cat([S.c, torch.tensor(fc)], 1)
        if k == 'train':
            m = torch.arange(x.shape[-1])[None] < S.nh[:, None]
            sd = [float(S.x[:, 0][m].std()), float(S.sd[1])]
        S.sd = torch.tensor(sd, dtype=torch.float32)
        if amp_norm:
            x, c = S.x.numpy().astype(np.float64), S.c.numpy()
            for i, n in enumerate(S.nh.tolist()):
                a = np.repeat(log_norm(np.sqrt((x[i, 0, :n].reshape(-1, 6) ** 2).mean(1)), amp_norm), 6)
                c[i, NCOND, :n], c[i, NCOND, n:] = a, a[-1]
            S.c = torch.tensor(c)
        o.append(S)
    return o


def residual():
    D, con = load(), json.load(open(f'{WEIGHTS}/constants.json'))
    tr, ho = residual_data(D, con)
    sd = torch.load(f'{WEIGHTS}/start/hourly.pt', map_location=dev)['net']
    w = sd['stem.weight']
    sd['stem.weight'] = torch.cat([w, torch.zeros_like(w[:, :1])], 1)                                       # the line enters with weight zero
    net = HourlyNet().to(dev)
    net.load_state_dict(sd)
    fit_hourly('residual', net, tr, ho, 2e-4 / 3, *((20, 5) if QUICK else (6000, 500)), 0, out('start/residual.pt'), reseed=True)


def final():
    D, con = load(), json.load(open(f'{WEIGHTS}/constants.json'))
    tr, ho = residual_data(D, con, torch.load(f'{WEIGHTS}/amplitude.pt', weights_only=False)['amp_norm'])
    net = HourlyNet().to(dev)
    net.load_state_dict(torch.load(f'{WEIGHTS}/start/residual.pt', map_location=dev)['net'])
    fit_hourly('final', net, tr, ho, 2e-4 / 3, *((8, 4) if QUICK else (1000, 500)), 0, out('hourly.pt'), keep_best=False)


if __name__ == '__main__':
    dict(residual=residual, amplitude=amplitude, final=final)[sys.argv[1]]()
