"""What the training scripts share. Losses are checked on 2019-2020 only; 2021-2025 is never read."""
import copy
import time

import numpy as np
import torch

from windgen import hourly
from windgen.inputs import TYPE_ID, TYPES, State, load_rhythm
from windgen.tokens import cross_entropy

dev = 'cuda'
CROP = 288                                       # hours


# ------------------------------------------------------------------ token networks
class SplitData:
    """real runs as tensors, and for every split type the list of its tokens: run, position, coarse and fine bin."""

    def __init__(self, runs, norm, bins, amp_norm, con):
        self.ts, self.amp_norm, self.con, self.M = State(runs, norm, dev).set_low(), amp_norm, con, load_rhythm(dev)
        self.tokens = {}
        for t in TYPES:
            L = []
            for b, q in enumerate(runs):
                i = np.nonzero(q['tok'][t]['ok'])[0]
                L.append((np.full(len(i), b), i, *bins[t].index(q['tok'][t]['x'][i])))
            self.tokens[t] = [torch.tensor(np.concatenate(z), dtype=torch.long, device=dev) for z in zip(*L)]


def split_loss(net, D, typ, inputs, n=0, gen=None, sel=None):
    """cross-entropy of n random tokens, or (evaluation) of the tokens sel. In training every group of optional inputs is hidden in 10 %."""
    b, i, c, f = D.tokens[typ]
    train = sel is None
    if train:
        sel = torch.randint(0, len(b), (n,), device=dev, generator=gen)
    b, i, c, f = b[sel], i[sel], c[sel], f[sel]
    drop = (torch.rand(len(b), 3, device=dev, generator=gen) < 0.1).float() if train else None
    x, role, mask, cond, *extra = inputs(D.ts, typ, b, i, D.M, D.con, D.amp_norm, drop)
    return cross_entropy(*net(x, role, mask, cond, torch.full((len(b),), TYPE_ID[typ], device=dev), c, *extra), c, f)


@torch.no_grad()
def split_loss_all(net, D, typ, inputs):
    """over every token of one type."""
    net.eval()
    n = len(D.tokens[typ][0])
    sa, sb, na, nb = 0., 0., 0, 0
    for k in range(0, n, 4096):
        sel = torch.arange(k, min(k + 4096, n), device=dev)
        a, b, m = split_loss(net, D, typ, inputs, sel=sel)
        sa, na, sb, nb = sa + float(a) * len(sel), na + len(sel), sb + float(b) * m, nb + m
    net.train()
    return sa / na + sb / max(nb, 1)


def step(opt, params, loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()


# ------------------------------------------------------------------ hourly network
class HourlyData:
    """targets x (wind, solar), conditions c, clear sky; random crops of 288 h that start on a 6-h boundary."""

    def __init__(self, runs, norm, amp_norm, sd):
        ts = State(runs, norm, dev)
        H = ts.doya.shape[1]
        pad = lambda a: np.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, H - a.shape[-1])])
        cs = torch.tensor(np.stack([pad(q['cs']) for q in runs]), dtype=torch.float32, device=dev)
        self.c, self.cs, self.nh = hourly.hourly_cond(ts, cs, amp_norm).cpu(), cs.cpu(), ts.nh.cpu()
        self.x = torch.tensor(np.stack([pad(np.stack(hourly.targets(q['v'], q['ghi'], q['cs'], *(q['h'][3][k] for k in ('V', 'E', 'Ecs'))))) for q in runs]),
                              dtype=torch.float32)
        self.sd = torch.tensor(sd, dtype=torch.float32)

    def crops(self, n, gen):
        b = torch.randint(0, len(self.x), (n,), generator=gen)
        a = (torch.rand(n, generator=gen) * ((self.nh[b] - CROP) // 6).float()).long() * 6
        i = a[:, None] + torch.arange(CROP)
        return ((self.x[b[:, None], :, i].transpose(1, 2) / self.sd[None, :, None]).to(dev), self.c[b[:, None], :, i].transpose(1, 2).to(dev),
                (self.cs[b[:, None], i] > 0).float().to(dev))


def diffusion_loss(net, x0, cond, day, gamma=5.0):
    """v-prediction with min-SNR weights; solar counts in daytime only."""
    t = (torch.randint(0, 1000, (len(x0),), device=x0.device).float() + 1) / 1000
    ab = hourly.abar(t)[:, None, None]
    n = torch.randn_like(x0)
    v = ab.sqrt() * n - (1 - ab).sqrt() * x0
    snr = (ab / (1 - ab)).squeeze()
    w = torch.clamp(snr, max=gamma) / (snr + 1)
    m = torch.stack([torch.ones_like(day), day], 1)
    e = ((net(ab.sqrt() * x0 + (1 - ab).sqrt() * n, t, cond) - v) ** 2 * m).sum((1, 2)) / m.sum((1, 2))
    return (w * e).mean()


def fit_hourly(name, net, train, hold, lr, steps, every, gen_seed, path, keep_best=True, reseed=False):
    """AdamW, 128 crops per step; the running average (0.995) of the weights is checked and saved: the best one or the last one.
    reseed: new noise seed after the first check (so were the shipped weights of that stage made)."""
    g = torch.Generator().manual_seed(0)
    fixed = [hold.crops(128, g) for _ in range(4)]
    torch.manual_seed(0)
    ema = copy.deepcopy(net).eval()
    ps = list(net.parameters())
    opt = torch.optim.AdamW(ps, lr=lr, weight_decay=.01)
    gen = torch.Generator().manual_seed(gen_seed)
    t0, best = time.time(), 1e9

    @torch.no_grad()
    def check(it):
        nonlocal best
        torch.manual_seed(123)
        h = float(np.mean([diffusion_loss(ema, *z).item() for z in fixed for _ in range(4)]))
        print(name, 'step', it, f'{time.time() - t0:.0f}s holdout', h, flush=True)
        if h < best or not keep_best:
            best = h
            torch.save(dict(net=ema.state_dict(), sd=[float(s) for s in train.sd]), path)
    check(0)
    if reseed:
        torch.manual_seed(0)
    for it in range(1, steps + 1):
        step(opt, ps, diffusion_loss(net, *train.crops(128, gen)))
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), ps):
                pe.lerp_(p, 1 - .995)
        if it % every == 0:
            check(it)
