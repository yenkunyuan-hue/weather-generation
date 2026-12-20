"""B6 sections 4-5 (and the second round of section 6): boundary weights from statistics phi, two estimators side by side.
G-cls : logistic regression real vs generated (classes balanced by weight, L2), log w = logit.
G-tilt: w = exp(theta.phi), theta = argmax E_real[theta.phi] - log E_gen[exp(theta.phi)] - lam |theta|^2 (normalised so that
        E_gen-train[w] = 1 before clipping).
Regularisation chosen by the holdout J = E_real-holdout[log w] - log E_gen-holdout[w] (clipped w); J <= 0 -> weight off (w = 1).
phi standardised with the pooled train mean / std. Real = train calendar years (holdout 2019-2020); generated = rows 0-179
(holdout 180-199) of b6_{gen}.npz.   python -m b1.b6_w r1 G0 | r2cls G1cls | r2tilt G1tilt"""
import json
import math
import os
import pickle
import sys
import time

import numpy as np
import torch

from b1.b4_prep import load
from b1.b6core import (PHI_LOW_NAMES, PHI_TOP_NAMES, WModel, phi_low, phi_low_np, phi_top, phi_top_np, site_stats)
from b1.core import SPL
from b1.prep import OUT

NTR = int(os.environ.get('B6_NTR', 180))
LAMS = (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.)
LW = math.log(20)
torch.set_num_threads(8)


def top_base(V24, m6, s6, sd):
    return phi_top_np(V24, m6, s6, sd)


def collect(D, Z, st):
    """base quantities per set: top (n, 6), low[s] (n, 3) for real-train, real-holdout, gen-train, gen-holdout."""
    sd = st['sig_d']
    out = {k: {'top': [], 3: [], 4: [], 5: []} for k in ('rtr', 'rho', 'gtr', 'gho')}

    def add(key, V, m6, s6):
        out[key]['top'].append(top_base(V[24], m6, s6, sd))
        for s in (3, 4, 5):
            kp, ka = SPL[s][1], SPL[s][2]
            out[key][s].append(phi_low_np(V[kp], V[ka], st['sig_l'][str(ka)]))

    for key, ys in (('rtr', D['yr_tr']), ('rho', D['yr_ho'])):
        for q in ys:
            add(key, {K: q['h'][K]['V'].astype(np.float64) for K in (24, 12, 6, 3)}, q['h'][144]['V'].astype(np.float64),
                q['given'][:, 0].astype(np.float64))
    for n, yi in enumerate(Z['year_idx']):
        q = D['yr_tr'][yi]
        add('gtr' if n < NTR else 'gho', {K: Z[f'V{K}'][n].astype(np.float64) for K in (24, 12, 6, 3)},
            Z['V144'][n].astype(np.float64), q['given'][:, 0].astype(np.float64))
    return {k: {l: np.concatenate(v) for l, v in d.items()} for k, d in out.items()}


def thresholds(B, lvl):
    if lvl == 'top':
        a = np.abs(B[:, 3])
        return (float(np.percentile(a, 90)), float(np.percentile(a, 99)))
    aL, aM = np.abs(B[:, 0]), np.abs(B[:, 1])
    return (float(np.percentile(aL, 99)), float(np.percentile(aL, 99.9)), float(np.percentile(aM, 99)), float(np.percentile(aM, 99.9)))


def fit_lin(Xr, Xg, kind, lam):
    """standardised inputs; returns coef (d,), b0."""
    Xr, Xg = torch.tensor(Xr), torch.tensor(Xg)
    d = Xr.shape[1]
    th = torch.zeros(d + 1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([th], lr=1, max_iter=500, tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn='strong_wolfe')

    def obj():
        opt.zero_grad()
        w, b = th[:d], th[d]
        if kind == 'cls':
            lr, lg = Xr @ w + b, Xg @ w + b
            loss = .5 * (torch.nn.functional.softplus(-lr).mean() + torch.nn.functional.softplus(lg).mean())
        else:
            lr, lg = Xr @ w, Xg @ w
            loss = -(lr.mean() - (torch.logsumexp(lg, 0) - math.log(len(lg))))
        loss = loss + lam * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(obj)
    w = th[:d].detach().numpy()
    b = float(th[d].detach()) if kind == 'cls' else float(-(np.logaddexp.reduce(Xg.numpy() @ w) - math.log(len(Xg))))
    return w, b


def J_of(lw_r, lw_g):
    return float(lw_r.mean() - (np.logaddexp.reduce(lw_g) - math.log(len(lw_g))))


def auc(sr, sg):
    s = np.concatenate([sr, sg])
    y = np.r_[np.ones(len(sr)), np.zeros(len(sg))]
    o = np.argsort(s, kind='mergesort')
    rk = np.empty(len(s))
    rk[o] = np.arange(1, len(s) + 1)
    return float((rk[y == 1].sum() - len(sr) * (len(sr) + 1) / 2) / (len(sr) * len(sg)))


def bal_ce(lr, lg):
    """balanced binary cross-entropy of logits (real = 1)."""
    sp = lambda x: np.logaddexp(0, x)
    return float(.5 * (sp(-lr).mean() + sp(lg).mean()))


def fit_level(C, lvl, names):
    phif = phi_top if lvl == 'top' else phi_low
    thr = thresholds(C['rtr'][lvl], lvl)
    P = {k: phif(C[k][lvl], thr) for k in C}
    mu = np.concatenate([P['rtr'], P['gtr']]).mean(0)
    sd = np.concatenate([P['rtr'], P['gtr']]).std(0)
    sd = np.where(sd > 1e-8, sd, 1.)
    S = {k: (v - mu) / sd for k, v in P.items()}
    res, models = {}, {}
    for kind in ('cls', 'tilt'):
        best = None
        path = []
        for lam in LAMS:
            w, b = fit_lin(S['rtr'], S['gtr'], kind, lam)
            lr = np.clip(S['rho'] @ w + b, -LW, LW)
            lg = np.clip(S['gho'] @ w + b, -LW, LW)
            J = J_of(lr, lg)
            path.append((lam, J))
            if best is None or J > best[0]:
                best = (J, lam, w, b)
        J, lam, w, b = best
        on = J > 0
        Wm = WModel(kind, mu, sd, w, b, thr, on)
        lr_raw, lg_raw = S['rho'] @ w + b, S['gho'] @ w + b
        lg = np.clip(lg_raw, -LW, LW)
        wg = np.exp(lg)
        wn = wg / wg.mean()
        r = dict(J=J, lam=lam, on=bool(on), path=path, coef=dict(zip(names, w.round(4).tolist())), b0=b,
                 auc=auc(lr_raw, lg_raw), w_p1=float(np.percentile(wg, 1)), w_p50=float(np.median(wg)), w_p99=float(np.percentile(wg, 99)),
                 at_lo=float((lg_raw <= -LW).mean()), at_hi=float((lg_raw >= LW).mean()),
                 ess_frac_holdout=float(wg.sum() ** 2 / (wg ** 2).sum() / len(wg)),
                 phi_weighted=dict(zip(names, (wn @ P['gho'] / len(wn)).round(4).tolist())))
        if kind == 'cls':
            r['ce'] = bal_ce(lr_raw, lg_raw)
            r['ce_vs_ln2'] = r['ce'] - math.log(2)
        models[kind] = Wm
        res[kind] = r
    res['phi_real_holdout'] = dict(zip(names, P['rho'].mean(0).round(4).tolist()))
    res['phi_real_train'] = dict(zip(names, P['rtr'].mean(0).round(4).tolist()))
    res['phi_gen_holdout'] = dict(zip(names, P['gho'].mean(0).round(4).tolist()))
    res['n'] = {k: int(len(v)) for k, v in P.items()}
    res['thr'] = thr
    return res, models


def main():
    tag, gen = sys.argv[1], sys.argv[2]
    t0 = time.time()
    D = load()
    st = site_stats()
    Z = np.load(f'{OUT}/b6_{gen}.npz')
    C = collect(D, Z, st)
    R, W = {}, {'cls': {}, 'tilt': {}}
    for lvl in ('top', 3, 4, 5):
        names = PHI_TOP_NAMES if lvl == 'top' else PHI_LOW_NAMES
        r, m = fit_level(C, lvl, names)
        R[str(lvl)] = r
        for k in ('cls', 'tilt'):
            W[k][lvl] = m[k]
        print(tag, lvl, 'n', r['n'], {k: dict(J=round(r[k]['J'], 4), on=r[k]['on'], auc=round(r[k]['auc'], 3), lam=r[k]['lam'],
                                               at=(round(r[k]['at_lo'], 4), round(r[k]['at_hi'], 4))) for k in ('cls', 'tilt')},
              'cls ce-ln2', round(r['cls']['ce_vs_ln2'], 4), flush=True)
        for nm in names:
            print('   ', f'{nm:14s}', 'real', r['phi_real_holdout'][nm], 'gen', r['phi_gen_holdout'][nm], 'cls', r['cls']['phi_weighted'][nm],
                  'tilt', r['tilt']['phi_weighted'][nm], flush=True)
    pickle.dump(W, open(f'{OUT}/b6_w_{tag}.pkl', 'wb'))
    R['sec'] = time.time() - t0
    json.dump(R, open(f'{OUT}/b6_w_{tag}.json', 'w'), indent=1)
    print('done', f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
