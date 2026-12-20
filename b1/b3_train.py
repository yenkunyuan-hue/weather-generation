"""B3 training. argv[1] = B3 | B3c. TopNet (tau1-4, sig5 [, CY]) first, then the lower AR3 network. CE only (coarse + fine)."""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from b1.b3core import (AR3, CALMT, CYData, LI, LOWT, TI_TOP, TState3, TopNet, build3, build_top, cy_targets, cy_tokens,
                       targets_np)
from b1.b3_prep import load
from b1.core import TState, nparams
from b1.prep import OUT

dev = os.environ.get('B1_DEV', 'cuda')
NCAT, PER = 8, 256


def types_of(var, top):
    if top:
        return ['T1', 'T2', 'T3', 'T4', 'S5'] + (['CY'] if var == 'B3c' else [])
    return [t for t in LOWT if var == 'B3c' or t not in CALMT]


def state(seqs, st, var):
    ts = TState3(TState(seqs, st, dev), seqs, dev)
    ts.calm_on = var == 'B3c'
    return ts


def cat_index(seqs, bins, types):
    out = {}
    for t in types:
        if t == 'CY':
            continue
        bb, ii, cc, ff = [], [], [], []
        for b, q in enumerate(seqs):
            d = q['b3']['tok'][t]
            i = np.nonzero(d['ok'])[0]
            c, f = targets_np(bins, t, d, i)
            bb.append(np.full(len(i), b)), ii.append(i), cc.append(c), ff.append(f)
        T = lambda z: torch.tensor(np.concatenate(z), dtype=torch.long, device=dev)
        out[t] = (T(bb), T(ii), T(cc), T(ff))
    return out


def ce(lc, lf, c, f):
    a = F.cross_entropy(lc, c)
    m = f >= 0
    b = F.cross_entropy(lf[m], f[m]) if m.any() else torch.zeros((), device=lc.device)
    return a, b, int(m.sum())


def run_cat(net, ts, idx, typ, n, gen, a6, train, top, cyd=None, bins=None):
    if typ == 'CY':
        b, a, L = cyd.rand(n, gen)
        qf, cond, Np, Na, Ha, Hb = cyd.stats(b, a, L)
        c, f, ok = cy_targets(bins['CY'], Np, Na, Ha, Hb)
        x, role, m, cond = cy_tokens(qf[ok], cond[ok])
        c, f = c[ok], f[ok]
    else:
        b, i, c, f = idx[typ]
        sel = torch.randint(0, len(b), (n,), device=dev, generator=gen) if train else \
            torch.randperm(len(b), device=dev, generator=gen)[:n]
        b, i, c, f = b[sel], i[sel], c[sel], f[sel]
        Q = len(b)
        if top:
            drop = (torch.rand(Q, 2, device=dev, generator=gen) < 0.1).float() if train else None
            x, role, m, cond = build_top(ts, typ, b, i, drop)
        else:
            drop = (torch.rand(Q, 3, device=dev, generator=gen) < 0.1).float() if train else None
            x, role, m, cond = build3(ts, typ, b, i, drop, a6)
    tt = torch.full((len(c),), (TI_TOP if top else LI)[typ], device=dev)
    lc, lf = net(x, role, m, cond, tt, c)
    return ce(lc, lf, c, f)


@torch.no_grad()
def evaluate(net, ts, idx, types, a6, n, top, cyd, bins):
    net.eval()
    res = {}
    for typ in types:
        g = torch.Generator(device=dev).manual_seed(0)
        a, b, nf = run_cat(net, ts, idx, typ, n, g, a6, False, top, cyd, bins)
        res[typ] = (float(a), float(b) if nf else None)
    net.train()
    return res


def score(r):
    return float(np.mean([a + (b or 0) for a, b in r.values()]))


def train(var, top, d, maxmin, evry):
    tr, ho, st, bins, a6 = d['tr'], d['ho'], d['st'], d['bins3'], d['a6']
    types = types_of(var, top)
    ts_tr, ts_ho = state(tr, st, var), state(ho, st, var)
    i_tr, i_ho = cat_index(tr, bins, types), cat_index(ho, bins, types)
    cy_tr, cy_ho = (CYData(tr, dev), CYData(ho, dev)) if 'CY' in types else (None, None)
    torch.manual_seed(0)
    net = (TopNet() if top else AR3()).to(dev)
    name = f'{var}_{"top" if top else "low"}'
    print(name, 'params', nparams(net), 'samples', {t: len(v[0]) for t, v in i_tr.items()}, flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01)
    gen = torch.Generator(device=dev).manual_seed(1)
    rng = np.random.default_rng(1)
    log, best, t0, step = [], 1e9, time.time(), 0
    while True:
        step += 1
        cats = [types[k] for k in rng.integers(0, len(types), NCAT)]
        loss = 0
        for typ in cats:
            a, b, _ = run_cat(net, ts_tr, i_tr, typ, PER, gen, a6, True, top, cy_tr, bins)
            loss = loss + (a + b) / len(cats)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        done = time.time() - t0 > maxmin * 60
        if step % evry == 0 or done:
            h = evaluate(net, ts_ho, i_ho, types, a6, 4096, top, cy_ho, bins)
            t = evaluate(net, ts_tr, i_tr, types, a6, 4096, top, cy_tr, bins)
            hm = score(h)
            log.append(dict(step=step, sec=time.time() - t0, loss=float(loss), hold=h, train=t, hold_mean=hm, train_mean=score(t)))
            print(f'{name} step {step} {time.time() - t0:.0f}s loss {float(loss):.4f} train {score(t):.4f} hold {hm:.4f}', flush=True)
            if hm < best:
                best = hm
                torch.save(dict(net=net.state_dict(), step=step), f'{OUT}/{name}_best.pt')
            json.dump(log, open(f'{OUT}/{name}_log.json', 'w'), indent=1)
        if done:
            break
    print(name, 'best', best, flush=True)


def main():
    var = sys.argv[1]
    which = sys.argv[2] if len(sys.argv) > 2 else 'top,low'
    d = load()
    if 'top' in which:
        train(var, True, d, float(os.environ.get('B3_TOPMIN', 5)), 200)
    if 'low' in which:
        train(var, False, d, float(os.environ.get('B3_LOWMIN', 22)), 500)


if __name__ == '__main__':
    main()
