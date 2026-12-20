"""B4 lookahead q_K (K = 6 d, 1 d, 12 h, 6 h): 2-layer MLP (width 64), CE (= NLL) on the 200 unconstrained B3 years
(rows 0-179 train, 180-199 holdout). 6 d: categorical vs beta-binomial, lower holdout NLL kept.
Calibration: per level, block-score distribution = convolution of the block's segment distributions at that level;
coverage of the central 50 % / 90 % intervals on holdout blocks. If 90 % coverage < 75 %: one discrete Gaussian sigma per
level (fit by block NLL on the training synthetic years) is convolved in; reported before / after."""
import json
import math
import os
import time

import numpy as np
import torch

from b1.b4_prep import load
from b1.b4_tree import thr_formal
from b1.b4core import BSEG, NBLK, QK, QNet, lconv, level_np, lgauss
from b1.prep import OUT

dev = os.environ.get('B1_DEV', 'cuda')
NTR = 180


def synth_levels(d, thr):
    Z = np.load(f'{OUT}/b4_qdata.npz')
    yrs = d['yr_tr']
    rows = []
    for n, yi in enumerate(Z['year_idx']):
        V = {K: Z[f'V{K}'][n] for K in (144, 24, 12, 6, 3)}
        rows.append({K: level_np(V, yrs[yi], K, thr) for K in QK})
    return rows


def block_dist(lp, K):
    """lp (n_seg, ny) log pmfs of one year at level K -> list of 12 block log pmfs."""
    out = []
    for b in range(NBLK):
        a, e = BSEG[b] * 144 // K, BSEG[b + 1] * 144 // K
        acc = lp[a]
        for k in range(a + 1, e):
            acc = lconv(acc, lp[k])
        out.append(acc)
    return out


def interval(lp, lo_q, hi_q):
    c = torch.cumsum(lp.exp(), -1)
    return int((c < lo_q).sum()), int((c < hi_q).sum())


def calib(rows, nets, K, sig=0.):
    nll, c50, c90 = [], [], []
    for R in rows:
        X, Y, _, _ = R[K]
        with torch.no_grad():
            lp = nets[K].dist(torch.tensor(X, dtype=torch.float32, device=dev))
        Yb = [int(Y[BSEG[b] * 144 // K:BSEG[b + 1] * 144 // K].sum()) for b in range(NBLK)]
        for b, bd in enumerate(block_dist(lp, K)):
            if sig > 0:
                kern, w = lgauss(sig, dev)
                bd = lconv(bd, kern)[w:w + len(bd)]
                bd = bd - torch.logsumexp(bd, 0)
            y = Yb[b]
            nll.append(-float(bd[y]) if y < len(bd) else 50.)
            a, e = interval(bd, .25, .75)
            c50.append(a <= y <= e)
            a, e = interval(bd, .05, .95)
            c90.append(a <= y <= e)
    return dict(nll=float(np.mean(nll)), cov50=float(np.mean(c50)), cov90=float(np.mean(c90)))


def train_q(K, kind, rows):
    X = np.concatenate([R[K][0] for R in rows[:NTR]])
    Y = np.concatenate([R[K][1] for R in rows[:NTR]])
    Xh = np.concatenate([R[K][0] for R in rows[NTR:]])
    Yh = np.concatenate([R[K][1] for R in rows[NTR:]])
    T = lambda a, dt=torch.float32: torch.tensor(a, dtype=dt, device=dev)
    X, Y, Xh, Yh = T(X), T(Y, torch.long), T(Xh), T(Yh, torch.long)
    torch.manual_seed(0)
    net = QNet(K, kind).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    g = torch.Generator(device=dev).manual_seed(0)
    best, state, bs = 1e9, None, 2048
    for step in range(1, 6001):
        i = torch.randint(0, len(Y), (bs,), device=dev, generator=g)
        loss = -net.logp(X[i]).gather(1, Y[i, None]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 250 == 0:
            with torch.no_grad():
                h = float(-net.logp(Xh).gather(1, Yh[:, None]).mean())
            if h < best:
                best, state = h, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        tr = float(-net.logp(X).gather(1, Y[:, None]).mean())
    return net, dict(hold_nll=best, train_nll=tr, n_train=len(Y), n_hold=len(Yh))


def main():
    t0 = time.time()
    d = load()
    thr = thr_formal(d)
    rows = synth_levels(d, thr)
    res, nets = {}, {}
    for K in QK:
        cands = ['cat', 'bb'] if K == 144 else ['cat']
        best = None
        for kind in cands:
            net, r = train_q(K, kind, rows)
            res[f'{K}_{kind}'] = r
            print(K, kind, r, f'{time.time() - t0:.0f}s', flush=True)
            if best is None or r['hold_nll'] < best[1]['hold_nll']:
                best = (net, r, kind)
        nets[K] = best[0]
        res[f'{K}_chosen'] = best[2]
    for K in QK:
        c = calib(rows[NTR:], nets, K)
        res[f'calib_{K}'] = c
        sig = 0.
        if c['cov90'] < .75:
            grid = [s for s in (2, 4, 6, 8, 12, 16, 24, 32, 44, 60, 80, 108, 140)]
            fits = {s: calib(rows[:NTR:6], nets, K, s)['nll'] for s in grid}
            sig = float(min(fits, key=fits.get))
            res[f'sigma_fit_{K}'] = fits
            res[f'calib_{K}_widened'] = calib(rows[NTR:], nets, K, sig)
        nets[K].sigma = sig
        res[f'sigma_{K}'] = sig
        print('calib', K, c, 'sigma', sig, res.get(f'calib_{K}_widened'), f'{time.time() - t0:.0f}s', flush=True)
    torch.save({K: dict(sd=nets[K].state_dict(), kind=nets[K].kind, sigma=nets[K].sigma) for K in QK}, f'{OUT}/b4_q.pt')
    json.dump(res, open(f'{OUT}/b4_q.json', 'w'), indent=1)


def load_q(dev):
    ck = torch.load(f'{OUT}/b4_q.pt', map_location=dev)
    out = {}
    for K, c in ck.items():
        n = QNet(K, c['kind']).to(dev).eval()
        n.load_state_dict(c['sd'])
        n.sigma = c['sigma']
        out[K] = n
    return out


if __name__ == '__main__':
    main()
