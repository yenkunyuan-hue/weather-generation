"""DF3 control trainings (A6 diagnosis). argv[1] = s | m.
s: DF2 network (A6 as one input channel), trained from scratch (normal init).
m: same, and A6 also enters the modulation path (with doy / hour -> per-hour AdaLN scale / shift in every block).
4000 steps, holdout every 500 (same crops / seeds / loss as DF2), keep the best."""
import copy
import json
import math
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from b1.b2_df import CROP, DF2, tensors
from b1.b2_prep import load
from b1.df import NCOND, loss_fn
from b1.prep import OUT

dev = 'cuda'
STEPS = 4000


class DF3m(DF2):
    """A6 (cond channel NCOND) also goes into the AdaLN conditioning vector, next to doy / hour."""

    def __init__(self):
        super().__init__()
        self.cemb = nn.Linear(9, self.cemb.out_features)

    def forward(self, x, t, cond):
        fr = torch.exp(-math.log(10000) * torch.arange(32, device=x.device) / 32)
        te = self.temb(torch.cat([torch.sin(1000 * t[:, None] * fr), torch.cos(1000 * t[:, None] * fr)], -1))
        cm = torch.cat([cond[:, 16:24], cond[:, NCOND:NCOND + 1]], 1)
        c = F.silu(te[:, None] + self.cemb(cm.transpose(1, 2)))
        h = self.stem(torch.cat([x, cond], 1)).transpose(1, 2)
        for blk in self.blocks:
            h = blk(h, c)
        return self.out(h).transpose(1, 2)


def main(mode):
    torch.manual_seed(0)
    d = load()
    tr, ho, st, a6 = d['tr'], d['ho'], d['st'], d['a6']
    sd = torch.load(f'{OUT}/df_best.pt', map_location=dev)['sd']        # same target scaling as DF1 / DF2
    torch.manual_seed(0)
    net = (DF2() if mode == 's' else DF3m()).to(dev)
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

    log, t0, best = [], time.time(), 1e9
    name = f'df3{mode}'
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
            print(f'{name} step {step} {time.time() - t0:.0f}s loss {loss.item():.4f} hold {h:.4f}', flush=True)
            if h < best:
                best = h
                torch.save(dict(net=ema.state_dict(), step=step, sd=sd), f'{OUT}/{name}_best.pt')
            json.dump(log, open(f'{OUT}/{name}_log.json', 'w'), indent=1)
    print(name, 'best', best, flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
