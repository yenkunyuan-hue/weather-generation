"""B3 DF3c: DF3-m network (A6 in the stem and in the AdaLN path) + one more stem channel: calm hours of the 3 h segment / 3.
Trained from scratch, 3000 steps, holdout every 500 (same crops / seeds / loss / lr / EMA as DF3), keep the best."""
import copy
import json
import time

import numpy as np
import torch
import torch.nn as nn

from b1.b2_df import CROP, cond2, tensors
from b1.b2_df3 import DF3m
from b1.b2_prep import load
from b1.core import CALM
from b1.df import NCOND, loss_fn
from b1.prep import OUT

dev = 'cuda'
STEPS = 3000


class DF3c(DF3m):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv1d(2 + NCOND + 2, self.stem.out_channels, 3, padding=1)


def calm_channel(c3, H):
    """c3 (B, N3) calm hours per 3 h segment -> (B, 1, H)."""
    return (c3 / 3).repeat_interleave(3, 1)[:, None, :H]


def calm3_real(seqs, n3):
    return torch.tensor(np.stack([np.pad((q['v'] < CALM).reshape(-1, 3).sum(1), (0, n3 - q['H'] // 3)) for q in seqs]),
                        dtype=torch.float32, device=dev)


def cond3(ts, a6, cs, c3):
    return torch.cat([cond2(ts, a6, cs), calm_channel(c3, cs.shape[1])], 1)


def main():
    torch.manual_seed(0)
    d = load()
    tr, ho, st, a6 = d['tr'], d['ho'], d['st'], d['a6']
    sd = torch.load(f'{OUT}/df_best.pt', map_location=dev)['sd']
    torch.manual_seed(0)
    net = DF3c().to(dev)
    ema = copy.deepcopy(net).eval()

    def tens(seqs):
        x, c, cs, nh = tensors(seqs, st, a6)
        c3 = calm3_real(seqs, c.shape[2] // 3)
        return x, torch.cat([c, calm_channel(c3, c.shape[2])], 1), cs, nh

    x_tr, c_tr, cs_tr, nh_tr = tens(tr)
    x_ho, c_ho, cs_ho, nh_ho = tens(ho)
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

    log, t0, best = [], time.time(), 1e9
    print('DF3c params', sum(p.numel() for p in net.parameters()), flush=True)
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
            log.append(dict(step=step, sec=time.time() - t0, loss=float(loss.detach()), hold=h))
            print(f'df3c step {step} {time.time() - t0:.0f}s loss {loss.item():.4f} hold {h:.4f}', flush=True)
            if h < best:
                best = h
                torch.save(dict(net=ema.state_dict(), step=step, sd=sd), f'{OUT}/df3c_best.pt')
            json.dump(log, open(f'{OUT}/df3c_log.json', 'w'), indent=1)
    print('df3c best', best, flush=True)


if __name__ == '__main__':
    main()
