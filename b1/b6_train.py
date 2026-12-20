"""B6 section 2: lower network from scratch on z tokens (W3 / W4 / W5 = (y - mu) / sigma from M, 32 x 32 bins per level),
k tokens and A6 unchanged. Inputs: B3 + mu, log sigma, signed 1st / 2nd differences, left child -> parent; AdaLN cond
+ 4 hour x doy products + 8-d site descriptor (zeros). CE only. Checkpoints per class (W3, W4, W5, A6, K) by holdout CE.
Auto selection per wind level: full-holdout CE of the Transformer z token vs the input-free z histogram (train years).
TopNet / DF3 not retrained. Writes b6_low_{G}_best.pt, b6_low_log.json, b6_sel.json, b6_hist.pkl."""
import json
import os
import pickle
import time

import numpy as np
import torch

from b1.b3_train import cat_index, ce, state
from b1.b3core import LI, NB
from b1.b4_prep import load
from b1.b6core import AR6, GROUPS, LOW_TYPES, WT, build6, load_m, prep6, site_stats
from b1.core import nparams
from b1.prep import OUT

dev = os.environ.get('B1_DEV', 'cuda')
NCAT, PER = 8, 256
ALPHA = 0.5


def run_cat(net, ts, idx, typ, n, gen, a6, train, m, st, sel=None):
    b, i, c, f = idx[typ]
    if sel is None:
        sel = torch.randint(0, len(b), (n,), device=dev, generator=gen) if train else \
            torch.randperm(len(b), device=dev, generator=gen)[:n]
    b, i, c, f = b[sel], i[sel], c[sel], f[sel]
    drop = (torch.rand(len(b), 3, device=dev, generator=gen) < 0.1).float() if train else None
    x, role, mk, cond = build6(ts, typ, b, i, m, st, drop, a6)
    lc, lf = net(x, role, mk, cond, torch.full((len(b),), LI[typ], device=dev), c)
    return ce(lc, lf, c, f)


@torch.no_grad()
def evaluate(net, ts, idx, types, a6, n, m, st):
    net.eval()
    res = {}
    for typ in types:
        g = torch.Generator(device=dev).manual_seed(0)
        a, b, nf = run_cat(net, ts, idx, typ, n, g, a6, False, m, st)
        res[typ] = (float(a), float(b) if nf else None)
    net.train()
    return res


def gscore(r, types):
    return float(np.mean([r[t][0] + (r[t][1] or 0) for t in types]))


@torch.no_grad()
def full_ce(net, ts, idx, typ, a6, m, st):
    """mean coarse + fine CE over all holdout tokens of typ (per-token sums; fine only where used)."""
    net.eval()
    b = idx[typ][0]
    sa, sb, na, nb = 0., 0., 0, 0
    for k in range(0, len(b), 4096):
        sel = torch.arange(k, min(k + 4096, len(b)), device=dev)
        a, bb, nf = run_cat(net, ts, idx, typ, 0, None, a6, False, m, st, sel)
        sa, na = sa + float(a) * len(sel), na + len(sel)
        sb, nb = sb + float(bb) * nf, nb + nf
    return sa / na + sb / max(nb, 1)


def hist_tables(idx_tr, typ):
    _, _, c, f = idx_tr[typ]
    c, f = c.cpu().numpy(), f.cpu().numpy()
    nc = np.bincount(c, minlength=NB) + ALPHA
    ncf = np.zeros((NB, NB)) + ALPHA
    m = f >= 0
    np.add.at(ncf, (c[m], f[m]), 1)
    return np.log(nc / nc.sum()), np.log(ncf / ncf.sum(1, keepdims=True))


def hist_ce(tab, idx, typ):
    _, _, c, f = idx[typ]
    c, f = c.cpu().numpy(), f.cpu().numpy()
    m = f >= 0
    return float(-tab[0][c].mean() - tab[1][c[m], f[m]].mean())


def main():
    t0 = time.time()
    st = site_stats()
    m = load_m(dev)
    d = prep6(load(), load_m('cpu'), st)
    tr, ho, sts, bins, a6 = d['tr'], d['ho'], d['st'], d['bins6'], d['a6']
    types = LOW_TYPES
    groups = GROUPS
    ts_tr, ts_ho = state(tr, sts, 'B3'), state(ho, sts, 'B3')
    i_tr, i_ho = cat_index(tr, bins, types), cat_index(ho, bins, types)
    # consistency: torch M (inputs at train time) vs numpy M (targets)
    q = tr[0]
    for t, s in WT.items():
        from b1.b6core import m_t
        from b1.core import SPL
        kp = SPL[s][1]
        ii = torch.arange(len(q['b6'][s]['mu']), device=dev)
        mu, ls, *_ = m_t(m, ts_tr, kp, torch.zeros_like(ii), ii, st)
        err = float(np.abs(mu.cpu().numpy() - q['b6'][s]['mu']).max())
        print('M torch vs numpy', t, 'max |mu diff|', err, flush=True)
        assert err < 1e-3, err
    torch.manual_seed(0)
    net = AR6().to(dev)
    print('b6_low params', nparams(net), 'samples', {t: len(v[0]) for t, v in i_tr.items()}, flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01)
    gen = torch.Generator(device=dev).manual_seed(1)
    rng = np.random.default_rng(1)
    maxmin, evry = float(os.environ.get('B6_LOWMIN', 22)), 500
    log, best, tt, step = [], {g: 1e9 for g in groups}, time.time(), 0
    while True:
        step += 1
        cats = [types[k] for k in rng.integers(0, len(types), NCAT)]
        loss = 0
        for typ in cats:
            a, b, _ = run_cat(net, ts_tr, i_tr, typ, PER, gen, a6, True, m, st)
            loss = loss + (a + b) / len(cats)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        done = time.time() - tt > maxmin * 60
        if step % evry == 0 or done:
            h = evaluate(net, ts_ho, i_ho, types, a6, 4096, m, st)
            t = evaluate(net, ts_tr, i_tr, types, a6, 4096, m, st)
            gh = {g: gscore(h, v) for g, v in groups.items()}
            log.append(dict(step=step, sec=time.time() - tt, loss=float(loss), hold=h, train=t, hold_groups=gh))
            print(f'b6_low step {step} {time.time() - tt:.0f}s train {gscore(t, types):.4f} hold', {g: round(v, 4) for g, v in gh.items()}, flush=True)
            for g, v in gh.items():
                if v < best[g]:
                    best[g] = v
                    torch.save(dict(net=net.state_dict(), step=step), f'{OUT}/b6_low_{g}_best.pt')
            json.dump(log, open(f'{OUT}/b6_low_log.json', 'w'), indent=1)
        if done:
            break
    # auto selection per wind level
    sel, hist = {}, {}
    for typ in WT:
        ck = torch.load(f'{OUT}/b6_low_{typ}_best.pt', map_location=dev)
        n2 = AR6().to(dev)
        n2.load_state_dict(ck['net'])
        ce_net = full_ce(n2, ts_ho, i_ho, typ, a6, m, st)
        tab = hist_tables(i_tr, typ)
        ce_h = hist_ce(tab, i_ho, typ)
        hist[typ] = tab
        sel[typ] = dict(ce_transformer=ce_net, ce_hist=ce_h, diff=ce_net - ce_h, use='transformer' if ce_net < ce_h else 'hist',
                        step=ck['step'], n_hold=int(len(i_ho[typ][0])))
        print('select', typ, sel[typ], flush=True)
    sel['best_steps'] = {g: torch.load(f'{OUT}/b6_low_{g}_best.pt', map_location='cpu')['step'] for g in groups}
    sel['params'] = nparams(net)
    sel['sec'] = time.time() - t0
    json.dump(sel, open(f'{OUT}/b6_sel.json', 'w'), indent=1)
    pickle.dump(hist, open(f'{OUT}/b6_hist.pkl', 'wb'))
    print('done', f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
