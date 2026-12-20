"""B4 CPU diagnostic: how much information about month-block calm the given quantities contain.
Samples: month blocks (BSEG) of calendar years; y = real calm hours of the block (v < 4.47, calendar hours only).
Inputs (given quantities only): the block's 6-d segment m6, s6 (summaries), the covering 24-d window knob
(mean, daily std, hourly q10 / q25 / q50; averaged over the block's segments, min q10), doy, block length.
Models: ridge and gradient boosting (sklearn), the one with the lower holdout (2019-2020) RMSE is kept; train 2005-2018.
Report on 2021-2025: block RMSE (h, relative), R^2, monthly calm RMS (pp, calendar months, block prediction spread
uniformly over the block's hours, as calm_mon_rms_pp), annual calm deviation per year.
Version +year: the annual calm fraction is an extra input and the block predictions are scaled to sum to it.
Side by side: targets of T-tree, 甲 (tree2, if trained), 乙 (quarters), 丙 (real) recomputed on CPU (8 draws per year;
CPU random numbers differ from the GPU evaluation), and realised values read from the evaluation JSONs."""
import json
import os
import pickle

import numpy as np
import torch
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from b1.b3core import TopNet
from b1.b4_prep import load
from b1.b4_tree import thr_formal, tree_sample
from b1.b4core import BSEG, NBLK, SU
from b1.core import CALM
from b1.prep import OUT

NS = 8


def blocks_of(q):
    nd = q['ndays']
    cal = np.arange(q['H']) < nd * 24
    calm = (q['v'] < CALM) & cal
    X, y, hrs = [], [], []
    for b in range(NBLK):
        s = np.arange(BSEG[b], BSEG[b + 1])
        a, e = BSEG[b] * 144, BSEG[b + 1] * 144
        m6, s6, kn = q['h'][144]['V'][s], q['given'][s, 0], q['knob'][s]
        ctr = (a + e) // 2
        X.append([m6.mean(), m6.std(), m6.min(), m6.max(), s6.mean(), s6.max(), *kn[:, :5].mean(0), kn[:, 2].min(),
                  np.sin(q['doya'][ctr]), np.cos(q['doya'][ctr]), len(s), (m6 < CALM).mean()])
        y.append(calm[a:e].sum())
        hrs.append(cal[a:e].sum())
    return np.array(X), np.array(y, float), np.array(hrs, float)


def month_pp(seqs, pred_blocks):
    """pred_blocks: list per year of (n, 12) predicted block calm hours -> RMS (pp) of calendar-month calm fraction."""
    dm = []
    for q, P in zip(seqs, pred_blocks):
        nd = q['ndays']
        H = nd * 24
        mon = (q['t0'] + np.arange(H).astype('timedelta64[h]')).astype('datetime64[M]').astype(np.int64) % 12 + 1
        _, _, hrs = blocks_of(q)
        blk = np.searchsorted(BSEG * 144, np.arange(H), side='right') - 1
        real = q['v'][:H] < CALM
        for p in np.atleast_2d(P):
            frac = (p / np.maximum(hrs, 1))[blk]
            for m in range(1, 13):
                sel = mon == m
                dm.append(frac[sel].mean() - real[sel].mean())
    return float(100 * np.sqrt(np.mean(np.square(dm))))


def scores(seqs, pred):
    """pred: list per year of (n, 12) block calm hours."""
    ys = [blocks_of(q)[1] for q in seqs]
    P = np.concatenate([np.atleast_2d(p) for p in pred])
    Y = np.concatenate([np.repeat(y[None], len(np.atleast_2d(p)), 0) for y, p in zip(ys, pred)])
    err = P - Y
    sst = ((Y - Y.mean()) ** 2).sum()
    ann = [float(np.atleast_2d(p).sum(1).mean() / y.sum() - 1) for y, p in zip(ys, pred)]
    ann_all = np.concatenate([np.atleast_2d(p).sum(1) / y.sum() - 1 for y, p in zip(ys, pred)])
    return dict(rmse_h=float(np.sqrt((err ** 2).mean())), rmse_rel=float(np.sqrt(((err / np.maximum(Y, 1)) ** 2).mean())),
                r2=float(1 - (err ** 2).sum() / sst), mon_rms_pp=month_pp(seqs, pred),
                annual_dev_per_year=ann, annual_in2=float((np.abs(ann_all) <= .02).mean()))


def fit_pick(Xtr, ytr, Xho, yho):
    sc = StandardScaler().fit(Xtr)
    best = None
    for a in (0.1, 1, 3, 10, 30, 100):
        m = Ridge(alpha=a).fit(sc.transform(Xtr), ytr)
        r = np.sqrt(((m.predict(sc.transform(Xho)) - yho) ** 2).mean())
        if best is None or r < best[0]:
            best = (r, ('ridge', a), lambda X, m=m: m.predict(sc.transform(X)))
    ridge = best
    best = None
    for depth in (2, 3):
        for n in (100, 300):
            m = GradientBoostingRegressor(max_depth=depth, n_estimators=n, learning_rate=0.05, subsample=0.8, random_state=0).fit(Xtr, ytr)
            r = np.sqrt(((m.predict(Xho) - yho) ** 2).mean())
            if best is None or r < best[0]:
                best = (r, ('gbr', depth, n), lambda X, m=m: m.predict(X))
    gb = best
    win = ridge if ridge[0] <= gb[0] else gb
    return win, dict(ridge_hold_rmse_frac=float(ridge[0]), ridge=ridge[1], gbr_hold_rmse_frac=float(gb[0]), gbr=gb[1], chosen=win[1])


def main():
    d = load()
    tr, ho, ev = d['yr_tr'], d['yr_ho'], [d['ev'][Y] for Y in sorted(d['ev'])]
    res = {}
    stack = lambda seqs: [blocks_of(q) for q in seqs]
    for ver in ('given', 'given+year'):
        def XY(seqs):
            Xs, ys, hs = [], [], []
            for q in seqs:
                X, y, h = blocks_of(q)
                if ver == 'given+year':
                    X = np.c_[X, np.full(len(X), y.sum() / h.sum())]
                Xs.append(X), ys.append(y / np.maximum(h, 1)), hs.append(h)
            return Xs, ys, hs
        Xtr, ytr, _ = XY(tr)
        Xho, yho, _ = XY(ho)
        Xev, yev, hev = XY(ev)
        win, info = fit_pick(np.concatenate(Xtr), np.concatenate(ytr), np.concatenate(Xho), np.concatenate(yho))
        pred = []
        for X, h, q in zip(Xev, hev, ev):
            p = np.clip(win[2](X), 0, 1) * h
            if ver == 'given+year':
                p = p * blocks_of(q)[1].sum() / p.sum()
            pred.append(p[None])
        res[f'regression_{ver}'] = dict(info, **scores(ev, pred))
        print(ver, res[f'regression_{ver}'], flush=True)
    # targets (CPU recomputation)
    sc = thr_formal()
    rep = [q for q in ev for _ in range(NS)]
    Hcal = np.array([(q['v'][:q['ndays'] * 24] < CALM).sum() for q in ev], float)
    tnet = TopNet().eval()
    tnet.load_state_dict(torch.load(f'{OUT}/B4_tree_best.pt', map_location='cpu')['net'])
    tbins = pickle.load(open(f'{OUT}/B4_tree_bins.pkl', 'rb'))
    split = lambda T: [T[i * NS:(i + 1) * NS] / SU for i in range(len(ev))]
    Tt = tree_sample(tnet, tbins, rep, torch.tensor(np.repeat(SU * Hcal, NS)), sc, 'cpu', 101).numpy()
    res['target_T-tree'] = scores(ev, split(Tt))
    from b1.b4_tree2 import Tree2, tree_roots
    Hb = np.stack([blocks_of(q)[1] for q in ev])
    Qr = np.stack([Hb[:, 3 * k:3 * k + 3].sum(1) for k in range(4)], 1) * SU
    Ty = tree_roots(tnet, tbins, rep, [(3 * k, 3, torch.tensor(np.repeat(Qr[:, k], NS))) for k in range(4)], sc, 'cpu', 101).numpy()
    res['target_乙'] = scores(ev, split(Ty))
    if os.path.exists(f'{OUT}/B4_tree2_best.pt'):
        t2 = Tree2().eval()
        t2.load_state_dict(torch.load(f'{OUT}/B4_tree2_best.pt', map_location='cpu')['net'])
        Tj = tree_roots(t2, tbins, rep, [(0, NBLK, torch.tensor(np.repeat(SU * Hcal, NS)))], sc, 'cpu', 101, rich=True).numpy()
        res['target_甲'] = scores(ev, split(Tj))
    res['target_丙'] = scores(ev, [h[None] for h in Hb])
    for k in [k for k in res if k.startswith('target')]:
        print(k, res[k], flush=True)
    # realised (evaluation JSONs, GPU runs)
    real = {}
    for f, cols in (('eval_b4L.json', ('L-0', 'L-all', 'L-all+jump', 'L-all T-real')), ('eval_b4T.json', ('L-all T-甲', 'L-all T-乙'))):
        if os.path.exists(f'{OUT}/{f}'):
            R = json.load(open(f'{OUT}/{f}'))
            for c in cols:
                if c in R:
                    real[c] = dict(mon_rms_pp=R[c]['calm_mon_rms_pp'], calm_in2=R[c]['calm']['in2'], calm_bias_per_year=R[c]['calm']['per_year'])
    res['realised'] = real
    print('realised', real, flush=True)
    json.dump(res, open(f'{OUT}/b4_diag.json', 'w'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
