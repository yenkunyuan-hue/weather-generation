"""B1-DF training: v-prediction, cosine 1000, Min-SNR-5, 12-d crops, batch 128, EMA 0.995, real 3 h skeleton."""
import copy
import json
import sys
import time

import numpy as np
import torch

from b1.core import TState
from b1.df import DF, hourly_cond, loss_fn, targets
from b1.prep import OUT, load

MAXMIN = float(sys.argv[1]) if len(sys.argv) > 1 else 40.0     # wall-clock budget, minutes
dev = 'cuda'
CROP = 288


def tensors(seqs, st):
    ts = TState(seqs, st, dev)
    cs = torch.tensor(np.stack([np.pad(q['cs'], (0, ts.doya.shape[1] - q['H'])) for q in seqs]), dtype=torch.float32, device=dev)
    cond = hourly_cond(ts.hk, ts.doya, ts.hoda, ts.knob, cs)
    xs = []
    for q in seqs:
        h = q['h']
        dd, dk = targets(q['v'], q['ghi'], q['cs'], h[3]['V'], h[3]['E'], h[3]['Ecs'])
        xs.append(np.pad(np.stack([dd, dk]), ((0, 0), (0, ts.doya.shape[1] - q['H']))))
    x = torch.tensor(np.stack(xs), dtype=torch.float32, device=dev)
    return x, cond, cs, ts.nh


def main():
    torch.manual_seed(0)
    d = load()
    tr, ho, st = d['tr'], d['ho'], d['st']
    x_tr, c_tr, cs_tr, nh_tr = tensors(tr, st)
    day = cs_tr > 0
    sd = (float(x_tr[:, 0][nh_tr[:, None] > torch.arange(x_tr.shape[2], device=dev)].std()), float(x_tr[:, 1][day].std()))
    print('sd d, dk', sd, flush=True)
    x_ho, c_ho, cs_ho, nh_ho = tensors(ho, st)
    net = DF().to(dev)
    ema = copy.deepcopy(net).eval()
    print('DF params', sum(p.numel() for p in net.parameters()), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=0.01)
    g = torch.Generator(device=dev).manual_seed(0)

    def crops(x, c, cs, nh, n, gen):
        b = torch.randint(0, x.shape[0], (n,), device=dev, generator=gen)
        st0 = (torch.rand(n, device=dev, generator=gen) * ((nh[b] - CROP) // 3).float()).long() * 3
        idx = st0[:, None] + torch.arange(CROP, device=dev)
        xx = x[b[:, None], :, idx].transpose(1, 2) / torch.tensor(sd, device=dev)[None, :, None]
        cc = c[b[:, None], :, idx].transpose(1, 2)
        return xx, cc, (cs[b[:, None], idx] > 0).float()

    hold = [crops(x_ho, c_ho, cs_ho, nh_ho, 128, g) for _ in range(4)]
    log, best, t0, step = [], 1e9, time.time(), 0
    json.dump(dict(sd=sd), open(f'{OUT}/df_sd.json', 'w'))
    while True:
        step += 1
        xx, cc, km = crops(x_tr, c_tr, cs_tr, nh_tr, 128, None)
        loss = loss_fn(net, xx, cc, km)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), net.parameters()):
                pe.lerp_(p, 1 - 0.995)
        done = time.time() - t0 > MAXMIN * 60
        if step % 500 == 0 or done:
            torch.manual_seed(123)
            with torch.no_grad():
                hl = float(np.mean([loss_fn(ema, *h).item() for h in hold for _ in range(4)]))
            torch.manual_seed(step)
            log.append(dict(step=step, sec=time.time() - t0, loss=float(loss), hold=hl))
            print(f'step {step} {time.time() - t0:.0f}s loss {loss.item():.4f} hold {hl:.4f}', flush=True)
            torch.save(dict(net=ema.state_dict(), step=step, sd=sd), f'{OUT}/df_last.pt')
            if hl < best:
                best = hl
                torch.save(dict(net=ema.state_dict(), step=step, sd=sd), f'{OUT}/df_best.pt')
            json.dump(log, open(f'{OUT}/df_log.json', 'w'), indent=1)
        if done:
            break
    print('best hold', best)


if __name__ == '__main__':
    main()
