"""B4 block tree: S_year -> 12 month-block scores T_b (B3-c calm-tree code, unit = score, leaves = month blocks).
Split of a node of nb blocks at (nb + 1) // 2 blocks. Training on random intervals of the train calendar years:
start at any 6-d segment, nb in 2..12 blocks of 5 segments (an interval ending one segment before the year end is
extended to the end -> 6-segment last block). Inputs relative (as CYData). TopNet architecture, one token type, CE only.
Checkpoint by holdout CE (holdout = 2019, 2020 calendar years)."""
import json
import os
import pickle
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from b1.b2core import Bins2
from b1.b3core import SMALLN, TopNet, calm_decode, cy_tokens
from b1.b4_prep import load
from b1.b4core import BSEG, NBLK, SMAX3
from b1.core import NB, nparams
from b1.prep import OUT

dev = os.environ.get('B1_DEV', 'cuda')


class BTData:
    def __init__(self, seqs, sc, dev):
        n6 = max(q['H'] // 144 for q in seqs)
        P = lambda f: torch.tensor(np.stack([np.pad(np.r_[0, np.cumsum(f(q))], (0, n6 - q['H'] // 144))
                                             for q in seqs]), dtype=torch.float64, device=dev)
        self.cm = P(lambda q: q['h'][144]['V'])
        self.cs = P(lambda q: q['given'][:, 0])
        self.cc = P(lambda q: sc.seq_s(q).reshape(-1, 48).sum(1))
        self.doy = torch.tensor(np.stack([np.pad(q['doya'][72::144], (0, n6 - q['H'] // 144)) for q in seqs]),
                                dtype=torch.float32, device=dev)
        self.n6 = torch.tensor([q['H'] // 144 for q in seqs], device=dev)
        self.dev = dev

    def rand(self, n, gen):
        b = torch.randint(0, len(self.n6), (n,), device=self.dev, generator=gen)
        n6 = self.n6[b]
        nb = 2 + (torch.rand(n, device=self.dev, generator=gen) * 11).long()
        a = (torch.rand(n, device=self.dev, generator=gen) * (n6 - 5 * nb + 1).float()).long()
        e = a + 5 * nb
        e = torch.where(e == n6 - 1, n6, e)
        h = a + 5 * ((nb + 1) // 2)
        return b, a, h, e, nb

    def stats(self, b, a, h, e, nb, N=None):
        m = lambda c, x, y: (c[b, y] - c[b, x]).float()
        L, La = (e - a).float(), (h - a).float()
        Np = m(self.cc, a, e) if N is None else N
        Na = m(self.cc, a, h)
        mP, mA, mB = m(self.cm, a, e) / L, m(self.cm, a, h) / La, m(self.cm, h, e) / (L - La)
        sP, sA, sB = m(self.cs, a, e) / L, m(self.cs, a, h) / La, m(self.cs, h, e) / (L - La)
        Ha, Hb = 48 * SMAX3 * La, 48 * SMAX3 * (L - La)       # max score of each half
        D = self.doy.shape[1] - 1
        dA = self.doy[b, torch.div(a + h - 1, 2, rounding_mode='floor').clamp(max=D)]
        dB = self.doy[b, torch.div(h + e - 1, 2, rounding_mode='floor').clamp(max=D)]
        dP = self.doy[b, torch.div(a + e - 1, 2, rounding_mode='floor').clamp(max=D)]
        lo, hi = (Np - Hb).clamp_min(0), torch.minimum(Np, Ha)
        qf = torch.stack([Np / (Ha + Hb), torch.log2(nb.float()) / 4, La / L, mA / mP.clamp_min(1e-3),
                          mB / mP.clamp_min(1e-3), sA / sP.clamp_min(1e-3), sB / sP.clamp_min(1e-3),
                          torch.sin(dA), torch.cos(dA), torch.sin(dB), torch.cos(dB), (Np <= SMALLN).float(),
                          torch.where(Np <= SMALLN, Np / SMALLN, torch.zeros_like(Np)), lo / Ha, hi / Ha, (mP - 5) / 3], -1)
        cond = torch.stack([torch.sin(dP), torch.cos(dP), torch.sin(2 * dP), torch.cos(2 * dP)], -1)
        return qf, cond, Np, Na, Ha, Hb


def targets(bins, Np, Na, Ha, Hb):
    lo, hi = (Np - Hb).clamp_min(0), torch.minimum(Np, Ha)
    ok = hi > lo
    small = Np <= SMALLN
    frac = torch.where(ok, (Na - lo) / (hi - lo).clamp_min(1), torch.zeros_like(Na)).cpu().numpy()
    c = torch.tensor(bins.coarse(frac), device=Np.device)
    f = torch.tensor(bins.fine(frac, c.cpu().numpy()), device=Np.device)
    cls = (Na - lo).long()
    return torch.where(small, cls, c), torch.where(small, torch.full_like(cls, -100), f), ok


def batch(D, bins, n, gen):
    b, a, h, e, nb = D.rand(n, gen)
    qf, cond, Np, Na, Ha, Hb = D.stats(b, a, h, e, nb)
    c, f, ok = targets(bins, Np, Na, Ha, Hb)
    x, role, m, cnd = cy_tokens(qf[ok], cond[ok])
    return x, role, m, cnd, c[ok], f[ok]


def loss_of(net, bt):
    x, role, m, cnd, c, f = bt
    lc, lf = net(x, role, m, cnd, torch.zeros(len(c), dtype=torch.long, device=x.device), c)
    a = F.cross_entropy(lc, c)
    mm = f >= 0
    return a, F.cross_entropy(lf[mm], f[mm]) if mm.any() else torch.zeros((), device=x.device)


def fit_bins(D, n=200000):
    g = torch.Generator(device=D.dev).manual_seed(0)
    b, a, h, e, nb = D.rand(n, g)
    _, _, Np, Na, Ha, Hb = D.stats(b, a, h, e, nb)
    lo, hi = (Np - Hb).clamp_min(0), torch.minimum(Np, Ha)
    ok = (hi > lo) & (Np > SMALLN)
    return Bins2(((Na - lo) / (hi - lo).clamp_min(1))[ok].cpu().numpy())


def thr_formal(d=None):
    """the formal score (b4_score.pkl: Score object, unit 1/4 h)."""
    return pickle.load(open(f'{OUT}/b4_score.pkl', 'rb'))


def main(maxmin=5.):
    d = load()
    thr = thr_formal(d)
    Dtr, Dho = BTData(d['yr_tr'], thr, dev), BTData(d['yr_ho'], thr, dev)
    bins = fit_bins(Dtr)
    pickle.dump(bins, open(f'{OUT}/B4_tree_bins.pkl', 'wb'))
    torch.manual_seed(0)
    net = TopNet().to(dev)
    print('tree params', nparams(net), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01)
    gen = torch.Generator(device=dev).manual_seed(1)
    gh = torch.Generator(device=dev).manual_seed(0)
    hob = batch(Dho, bins, 8192, gh)
    trb = batch(Dtr, bins, 8192, torch.Generator(device=dev).manual_seed(0))
    log, best, t0, step = [], 1e9, time.time(), 0
    while True:
        step += 1
        a, b = loss_of(net, batch(Dtr, bins, 1024, gen))
        opt.zero_grad(set_to_none=True)
        (a + b).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        done = time.time() - t0 > maxmin * 60
        if step % 200 == 0 or done:
            net.eval()
            with torch.no_grad():
                h = [float(z) for z in loss_of(net, hob)]
                t = [float(z) for z in loss_of(net, trb)]
            net.train()
            log.append(dict(step=step, sec=time.time() - t0, hold=h, train=t))
            print(f'tree step {step} {time.time() - t0:.0f}s train {t} hold {h}', flush=True)
            if sum(h) < best:
                best = sum(h)
                torch.save(dict(net=net.state_dict(), step=step), f'{OUT}/B4_tree_best.pt')
            json.dump(log, open(f'{OUT}/B4_tree_log.json', 'w'), indent=1)
        if done:
            break
    print('tree best', best, flush=True)


@torch.no_grad()
def tree_sample(net, bins, seqs, Syear, sc, dev, seed):
    """seqs: one per row (given quantities), Syear (B,) float -> T (B, 12) float (integer valued), sum = Syear."""
    D = BTData(seqs, sc, dev)
    B = len(seqs)
    bb = torch.arange(B, device=dev)
    gen = torch.Generator(device=dev).manual_seed(seed)
    T = torch.zeros(B, NBLK, device=dev)
    mid = torch.tensor((bins.fe[:, :-1] + bins.fe[:, 1:]) / 2, dtype=torch.float32, device=dev)
    q = [(0, NBLK, Syear.float())]
    while q:
        ab, nb, N = q.pop(0)
        if nb == 1:
            T[:, ab] = N
            continue
        La = (nb + 1) // 2
        F_ = lambda v: torch.full((B,), int(v), device=dev)
        a, h, e = F_(BSEG[ab]), F_(BSEG[ab + La]), F_(BSEG[ab + nb])
        qf, cond, Np, _, Ha, Hb = D.stats(bb, a, h, e, F_(nb), N)
        lo, hi = (N - Hb).clamp_min(0), torch.minimum(N, Ha)
        small = N <= SMALLN
        ncls = torch.where(small, (hi - lo + 1).long(), torch.full_like(N, NB).long())
        x, role, m, cnd = cy_tokens(qf, cond)
        hq = net.trunk(x, role, m, cnd, torch.zeros(B, dtype=torch.long, device=dev))
        lc = net.head_c(hq).masked_fill(torch.arange(NB, device=dev)[None] >= ncls[:, None], -1e9)
        c = torch.multinomial(torch.softmax(lc, -1), 1, generator=gen).squeeze(1)
        f = torch.multinomial(torch.softmax(net.fine(hq, c), -1), 1, generator=gen).squeeze(1)
        Na = calm_decode(N, Ha, Hb, small, c, mid[c, f])
        q += [(ab, La, Na), (ab + La, nb - La, N - Na)]
    return T


if __name__ == '__main__':
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 5.)
