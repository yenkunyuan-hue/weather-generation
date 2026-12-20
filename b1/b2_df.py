"""DF2: round-1 DF (step 2000) + one input channel A6 (log, z-scored, up-sampled to 1 h), zero-init; 2000 steps, holdout every 500."""
import copy
import json
import time

import numpy as np
import torch
import torch.nn as nn

from b1.b2core import A6_EPS, TState2
from b1.b2_prep import load
from b1.core import TState
from b1.df import DF, NCOND, hourly_cond, loss_fn, targets
from b1.prep import OUT

dev = 'cuda'
CROP, STEPS = 288, 2000


class DF2(DF):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv1d(2 + NCOND + 1, self.stem.out_channels, 3, padding=1)


def df2_from_df1(sd1):
    net = DF2()
    sd = dict(sd1)
    w = sd['stem.weight']
    sd['stem.weight'] = torch.cat([w, torch.zeros(w.shape[0], 1, w.shape[2], device=w.device)], 1)
    net.load_state_dict(sd)
    return net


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


def main():
    torch.manual_seed(0)
    d = load()
    tr, ho, st, a6 = d['tr'], d['ho'], d['st'], d['a6']
    ck = torch.load(f'{OUT}/df_best.pt', map_location=dev)
    sd = ck['sd']
    net = df2_from_df1(ck['net']).to(dev)
    ema = copy.deepcopy(net).eval()
    x_tr, c_tr, cs_tr, nh_tr = tensors(tr, st, a6)
    x_ho, c_ho, cs_ho, nh_ho = tensors(ho, st, a6)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=0.01)
    g = torch.Generator(device=dev).manual_seed(0)

    def crops(x, c, cs, nh, n, gen):
        b = torch.randint(0, x.shape[0], (n,), device=dev, generator=gen)
        st0 = (torch.rand(n, device=dev, generator=gen) * ((nh[b] - CROP) // 6).float()).long() * 6
        idx = st0[:, None] + torch.arange(CROP, device=dev)
        xx = x[b[:, None], :, idx].transpose(1, 2) / torch.tensor(sd, device=dev)[None, :, None]
        return xx, c[b[:, None], :, idx].transpose(1, 2), (cs[b[:, None], idx] > 0).float()

    hold = [crops(x_ho, c_ho, cs_ho, nh_ho, 128, g) for _ in range(4)]

    def hl(m):
        torch.manual_seed(123)
        with torch.no_grad():
            return float(np.mean([loss_fn(m, *h).item() for h in hold for _ in range(4)]))

    log, t0 = [dict(step=0, hold=hl(ema))], time.time()
    best = log[0]['hold']
    torch.save(dict(net=ema.state_dict(), step=0, sd=sd), f'{OUT}/df2_best.pt')
    print('step 0 hold', best, flush=True)
    for step in range(1, STEPS + 1):
        torch.manual_seed(1000 + step)
        xx, cc, km = crops(x_tr, c_tr, cs_tr, nh_tr, 128, None)
        loss = loss_fn(net, xx, cc, km)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), net.parameters()):
                pe.lerp_(p, 1 - 0.995)
        if step % 500 == 0:
            h = hl(ema)
            log.append(dict(step=step, sec=time.time() - t0, loss=float(loss), hold=h))
            print(f'step {step} {time.time() - t0:.0f}s loss {loss.item():.4f} hold {h:.4f}', flush=True)
            if h < best:
                best = h
                torch.save(dict(net=ema.state_dict(), step=step, sd=sd), f'{OUT}/df2_best.pt')
            json.dump(log, open(f'{OUT}/df2_log.json', 'w'), indent=1)
    print('best', best)


if __name__ == '__main__':
    main()
