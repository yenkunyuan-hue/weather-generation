"""B4 target variant 甲: block tree that additionally sees, per 6-d segment of the node, the segment mean and std
(m6, s6) and the 24-d window hourly q10 / q25 / q50 (knob columns 2-4). All already among the given quantities;
the annual total (4 H_year) stays the only calm input. Same splits, token, bins, CE as b4_tree; query token = the
b4_tree query features; one extra token per segment of the node (mask outside). Checkpoint by holdout CE.
Also: tree_roots(), the tree sampler starting from arbitrary block intervals (used for 乙: calendar quarters)."""
import json
import math
import os
import pickle
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from b1.b3core import FEATT, SMALLN, Net3, calm_decode
from b1.b4_prep import load
from b1.b4_tree import BTData, fit_bins, targets, thr_formal
from b1.b4core import BSEG, NBLK
from b1.core import NB, nparams
from b1.prep import OUT

dev = os.environ.get('B1_DEV', 'cuda')
NSEG = 61


def Tree2():
    return Net3(FEATT, 2, 1, 4, d=64, heads=4, nblk=2, p=0.2)


class BT2(BTData):
    def __init__(self, seqs, sc, dev):
        super().__init__(seqs, sc, dev)
        S = []
        for q in seqs:
            n6 = q['H'] // 144
            f = np.stack([(q['h'][144]['V'][:n6] - 5) / 3, q['given'][:n6, 0] / 3, (q['knob'][:n6, 2] - 5) / 3,
                          (q['knob'][:n6, 3] - 5) / 3, (q['knob'][:n6, 4] - 5) / 3], -1)
            S.append(np.pad(f, ((0, NSEG - n6), (0, 0))))
        self.seg = torch.tensor(np.stack(S), dtype=torch.float32, device=dev)

    def tokens(self, b, a, h, e, qf, cond):
        Q = len(b)
        k = torch.arange(NSEG, device=self.dev)[None]
        inside = (k >= a[:, None]) & (k < e[:, None])
        inA = (k < h[:, None]).float()
        rel = (k - a[:, None]).float() / (e - a).float()[:, None]
        dy = self.doy[b][:, :NSEG] if self.doy.shape[1] >= NSEG else F.pad(self.doy[b], (0, NSEG - self.doy.shape[1]))
        seg = torch.cat([self.seg[b], inA[..., None], (1 - inA)[..., None], rel[..., None],
                         torch.sin(dy)[..., None], torch.cos(dy)[..., None]], -1) * inside[..., None]
        x = torch.zeros(Q, 1 + NSEG, FEATT, device=self.dev)
        x[:, 0, :qf.shape[1]] = qf
        x[:, 1:, :seg.shape[-1]] = seg
        mask = torch.cat([torch.zeros(Q, 1, dtype=torch.bool, device=self.dev), ~inside], 1)
        role = torch.cat([torch.zeros(1, dtype=torch.long, device=self.dev), torch.ones(NSEG, dtype=torch.long, device=self.dev)])
        return x, role, mask, cond


def batch2(D, bins, n, gen):
    b, a, h, e, nb = D.rand(n, gen)
    qf, cond, Np, Na, Ha, Hb = D.stats(b, a, h, e, nb)
    c, f, ok = targets(bins, Np, Na, Ha, Hb)
    x, role, m, cnd = D.tokens(b[ok], a[ok], h[ok], e[ok], qf[ok], cond[ok])
    return x, role, m, cnd, c[ok], f[ok]


def loss_of(net, bt):
    x, role, m, cnd, c, f = bt
    lc, lf = net(x, role, m, cnd, torch.zeros(len(c), dtype=torch.long, device=x.device), c)
    mm = f >= 0
    return F.cross_entropy(lc, c), F.cross_entropy(lf[mm], f[mm]) if mm.any() else torch.zeros((), device=x.device)


def main(maxmin=6.):
    d = load()
    sc = thr_formal()
    Dtr, Dho = BT2(d['yr_tr'], sc, dev), BT2(d['yr_ho'], sc, dev)
    bins = pickle.load(open(f'{OUT}/B4_tree_bins.pkl', 'rb'))
    torch.manual_seed(0)
    net = Tree2().to(dev)
    print('tree2 params', nparams(net), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01)
    gen = torch.Generator(device=dev).manual_seed(1)
    hob = batch2(Dho, bins, 8192, torch.Generator(device=dev).manual_seed(0))
    trb = batch2(Dtr, bins, 8192, torch.Generator(device=dev).manual_seed(0))
    log, best, t0, step = [], 1e9, time.time(), 0
    while True:
        step += 1
        a, b = loss_of(net, batch2(Dtr, bins, 1024, gen))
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
            print(f'tree2 step {step} {time.time() - t0:.0f}s train {t} hold {h}', flush=True)
            if sum(h) < best:
                best = sum(h)
                torch.save(dict(net=net.state_dict(), step=step), f'{OUT}/B4_tree2_best.pt')
            json.dump(log, open(f'{OUT}/B4_tree2_log.json', 'w'), indent=1)
        if done:
            break
    print('tree2 best', best, flush=True)


@torch.no_grad()
def tree_roots(net, bins, seqs, roots, sc, dev, seed, rich=False):
    """roots: list of (first block, number of blocks, N tensor (B,)) -> T (B, 12). rich: 甲 network (segment tokens)."""
    from b1.b3core import cy_tokens
    D = (BT2 if rich else BTData)(seqs, sc, dev)
    B = len(seqs)
    bb = torch.arange(B, device=dev)
    gen = torch.Generator(device=dev).manual_seed(seed)
    T = torch.zeros(B, NBLK, device=dev)
    mid = torch.tensor((bins.fe[:, :-1] + bins.fe[:, 1:]) / 2, dtype=torch.float32, device=dev)
    q = [(ab, nb, N.float()) for ab, nb, N in roots]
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
        x, role, m, cnd = D.tokens(bb, a, h, e, qf, cond) if rich else cy_tokens(qf, cond)
        hq = net.trunk(x, role, m, cnd, torch.zeros(B, dtype=torch.long, device=dev))
        lc = net.head_c(hq).masked_fill(torch.arange(NB, device=dev)[None] >= ncls[:, None], -1e9)
        c = torch.multinomial(torch.softmax(lc, -1), 1, generator=gen).squeeze(1)
        f = torch.multinomial(torch.softmax(net.fine(hq, c), -1), 1, generator=gen).squeeze(1)
        Na = calm_decode(N, Ha, Hb, small, c, mid[c, f])
        q += [(ab, La, Na), (ab + La, nb - La, N - Na)]
    return T


if __name__ == '__main__':
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 6.)
