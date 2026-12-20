"""B19 DR-c / DR-p: DF3 (K checkpoint, S1's) fine-tuned to draw the residual around the mean-preserving line f = I(m, 3).
Target (wind channel): r = (v - f) / V3 = d - g, g = f / V3 - 1 (relative, like the existing d = v / V3 - 1; block mean of r is 0
because f keeps every 3-h mean). New condition channel (f - 5) / 3 (as the 3-h mean channel), zero-init in the stem.
f is computed once on each whole real year (real neighbours), then cropped. Solar channel unchanged.
Sampling (sample_dr): the existing de-mean / v >= 0 scaling act on v = f + V3 r, i.e. on g + r per 3-h block.
lr = K's df lr / 3, up to 6000 steps (12000 if the holdout is still dropping), EMA 0.995, every 500 steps: Kasso holdout L2.
python -m b1.b19_dr DR-c | DR-p     -> b1/out/b19/m/COL.pt, COL@STEP.pt, COL.json"""
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from scipy.interpolate import CubicSpline, PchipInterpolator

import b1.b13_train as T
from b1.b2_df import CROP
from b1.df import NCOND, abar, loss_fn
from b1.prep import OUT

dev = 'cuda'
SM = bool(os.environ.get('B19_SMOKE'))
MD = f'{OUT}/b19/m' + ('/smk' if SM else '')
EVERY, MAX1, MAX2 = (5, 10, 20) if SM else (500, 6000, 12000)
LR = T.LR['df'] / 3
KIND = {'DR-c': 'cubic', 'DR-p': 'pchip'}
VMIN = .1
FCH = NCOND + 1                                  # index of the f channel (after A6)


def interp_means(x, K, kind='cubic'):
    """x (..., N) block means -> (..., N K) fine values whose block means are exactly x (B19 section 2)."""
    x = np.asarray(x, dtype=np.float64)
    t = np.arange(x.shape[-1] + 1) * K
    S = np.concatenate([np.zeros(x.shape[:-1] + (1,)), np.cumsum(x, -1) * K], -1)
    F = (CubicSpline if kind == 'cubic' else PchipInterpolator)(t, S, axis=-1)
    return np.diff(F(np.arange(x.shape[-1] * K + 1)), axis=-1)


def gline(f, V3r):
    """relative line g = f / V3 - 1 (torch or numpy)."""
    if torch.is_tensor(f):
        return f / V3r.clamp_min(VMIN) - 1
    return f / np.maximum(V3r, VMIN) - 1


def fchan(f):
    return (f - 5) / 3


class DRNet(T.SiteDF):
    """SiteDF with one more stem input (the f channel); A6 stays at cond[:, NCOND]."""

    def __init__(self, nsite, d=96, nblk=6):
        super().__init__(nsite, d=d, nblk=nblk)
        self.stem = nn.Conv1d(2 + NCOND + 2, d, 3, padding=1)


def from_k():
    net, ck = T.load_net('df', T.tag('K', 'df', 'K', 0) + '_all.pt', T.COLS['K']['size'])
    sz = T.SIZE['df'][T.COLS['K']['size']]
    dr = DRNet(ck['nsite'], **sz).to(dev)
    sd = dict(net.state_dict())
    w = sd['stem.weight']
    sd['stem.weight'] = torch.cat([w, torch.zeros(w.shape[0], 1, w.shape[2], device=w.device)], 1)
    dr.load_state_dict(sd)
    dr.site0.fill_(ck['site0'])
    return dr, ck


def load_dr(path):
    ck = torch.load(path, map_location=dev, weights_only=False)
    net = DRNet(ck['nsite'], **T.SIZE['df'][T.COLS['K']['size']]).to(dev)
    net.load_state_dict(ck['net'])
    net.site0.fill_(ck['site0'])
    return net.eval(), ck


class Data(T.DFData):
    """real pairs, target d -> r = d - g, condition + f channel; f on each whole year."""

    def __init__(self, part, kind, sd=None):
        super().__init__(['Kasso'], [0], part)
        x, c, nh = self.x.numpy().astype(np.float64), self.c.numpy(), self.nh.numpy()
        fc = np.zeros((len(x), 1, x.shape[-1]), np.float32)
        self.nneg = 0
        for i in range(len(x)):
            n = int(nh[i]) // 3 * 3
            V3r = 3 * c[i, 12, :n].astype(np.float64) + 5
            f = interp_means(V3r[::3], 3, kind)
            self.nneg += int((f < 0).sum())
            x[i, 0, :n] -= gline(f, V3r)
            fc[i, 0, :n] = fchan(f)
            fc[i, 0, n:] = fchan(5.)
        self.x = torch.tensor(x, dtype=torch.float32)
        self.c = torch.cat([self.c, torch.tensor(fc)], 1)
        self.sd0 = self.sd.clone()                                      # the existing DF3's sd (d, dk)
        if sd is None:                                                  # std of r on the training hours (solar sd unchanged)
            m = torch.arange(self.x.shape[-1])[None] < self.nh[:, None]
            sd = [float(self.x[:, 0][m].std()), float(self.sd[1])]
        self.sd = torch.tensor(sd, dtype=torch.float32)


def block_exact(r, g, cs, dk):
    """(B, H) unnormalised r and the line g -> r projected so that v = V3 (1 + g + r) keeps each 3-h mean and v >= 0 (the existing
    de-mean and min >= -1 scaling, applied to g + r), dk as b1.df.project."""
    from b1.df import project
    B, H = r.shape
    R = r.view(B, -1, 3)
    R = R - R.mean(-1, keepdim=True)
    D = g.view(B, -1, 3) + R
    m = D.amin(-1, keepdim=True)
    D = D * torch.where(m < -1, -1 / m, torch.ones_like(m))
    _, dk = project(torch.zeros_like(dk), dk, cs)
    return D.reshape(B, H), dk


@torch.no_grad()
def sample_dr(net, cond, cs, sd, g, x, steps, x0k=None):
    """b15s_gen.sample_x for DR: x in r units; x0k (B, 2, n) held normalised x0 in r units. -> d_tot = g + r (B, H), dk, x0 (r units)."""
    B = cond.shape[0]
    ts = torch.linspace(1, 0, steps + 1, device=cond.device)
    day = (cs > 0).float()
    for n in range(steps):
        t, tn = ts[n], ts[n + 1]
        ab, abn = abar(t.clamp(min=1e-3)), (abar(tn) if tn > 0 else torch.tensor(1.0, device=cond.device))
        o = net(x, t.expand(B), cond)
        x0 = ab.sqrt() * x - (1 - ab).sqrt() * o
        D, dk = block_exact(x0[:, 0] * sd[0], g, cs, x0[:, 1] * sd[1] * day)
        x0 = torch.stack([(D - g) / sd[0], dk / sd[1]], 1)
        if x0k is not None:
            x0[..., :x0k.shape[-1]] = x0k
        if tn <= 0:
            break
        eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
        x = abn.sqrt() * x0 + (1 - abn).clamp_min(0).sqrt() * eps
    return g + x0[:, 0] * sd[0], x0[:, 1] * sd[1] * day, x0


def main(col):
    os.makedirs(MD, exist_ok=True)
    if os.path.exists(f'{MD}/{col}.json'):
        print(col, 'done', flush=True)
        return
    t0 = time.time()
    kind = KIND[col]
    Tr = Data('tr', kind)
    Ho = Data('ho', kind, [float(s) for s in Tr.sd])
    print(col, 'r sd', [float(s) for s in Tr.sd], 'f<0 hours train/hold', Tr.nneg, Ho.nneg, flush=True)
    hold = T.df_hold_set(Ho)
    st_f = f'{MD}/{col}_state.pt'
    net, ck = from_k()
    ema = copy.deepcopy(net).eval()
    ps = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(ps, lr=LR, weight_decay=.01)
    gen = torch.Generator().manual_seed(0)
    log, it, mx = [], 0, MAX1
    if os.path.exists(st_f):                                            # resume (12 h limit)
        S = torch.load(st_f, map_location=dev, weights_only=False)
        net.load_state_dict(S['net']), ema.load_state_dict(S['ema']), opt.load_state_dict(S['opt'])
        gen.set_state(S['gen']), torch.set_rng_state(S['trng']), torch.cuda.set_rng_state(S['crng'])
        log, it, mx = S['log'], S['it'], S['mx']
        print(col, 'resumed at', it, flush=True)
    else:
        log.append(dict(step=0, main=T.df_hl(ema, hold, 0)))
        print(col, log[-1], flush=True)
        torch.manual_seed(0)
    sv = lambda m, f: torch.save(dict(net=m.state_dict(), nsite=ck['nsite'], site0=ck['site0'], sd=[float(s) for s in Tr.sd], kind=kind), f)
    while it < mx:
        it += 1
        x, c, km, s = Tr.crops(128, gen)
        net.site = s
        loss = loss_fn(net, x, c, km)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
        net.site = None
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), net.parameters()):
                pe.lerp_(p, 1 - .995)
        if it % EVERY == 0:
            log.append(dict(step=it, sec=time.time() - t0, loss=float(loss), main=T.df_hl(ema, hold, 0)))
            print(col, log[-1], flush=True)
            sv(ema, f'{MD}/{col}@{it}.pt')
            if it == mx == MAX1:                                        # still clearly dropping: best at the last check and > 0.5 % below 1000 steps earlier
                h = [r['main'] for r in log]
                if h[-1] == min(h) and h[-1] < (1 - .005) * log[-3]['main']:
                    mx = MAX2
                    print(col, 'holdout still dropping -> continue to', MAX2, flush=True)
            torch.save(dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), gen=gen.get_state(), trng=torch.get_rng_state(),
                            crng=torch.cuda.get_rng_state(), log=log, it=it, mx=mx), st_f)
    best = min(log, key=lambda r: r['main'])
    if best['step']:
        torch.save(torch.load(f'{MD}/{col}@{best["step"]}.pt', weights_only=False), f'{MD}/{col}.pt')
    else:
        sv(from_k()[0], f'{MD}/{col}.pt')
    json.dump(dict(col=col, kind=kind, lr=LR, sd=[float(s) for s in Tr.sd], f_neg_hours=[Tr.nneg, Ho.nneg], best=best, start=log[0],
                   continued=mx == MAX2, log=log, sec=time.time() - t0), open(f'{MD}/{col}.json', 'w'), indent=1)
    if os.path.exists(st_f):
        os.remove(st_f)
    print(col, 'best', best, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    for c_ in sys.argv[1].split(','):
        main(c_)
