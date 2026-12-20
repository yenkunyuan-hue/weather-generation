"""B5: month-block targets from a regression of block calm on the given quantities (T2, T3). CPU only.
R: gradient boosting (depth 2, 300 trees, lr 0.05, subsample 0.8; the model chosen in b4_diag), features = b4_diag
blocks_of (no annual calm), target c_b = H_b / calendar hours; trained 2005-2018. h_b = c_b x hours, w_b = h_b / sum h.
Out-of-fold h_b on 2005-2018 by leave-one-year-out (used for kappa).
T2: S_year (= 4 x calendar calm hours) split by w_b, largest remainder.
T3: tree 12 -> 6+6 -> 3+3 -> 2+1 -> 1+1; at each split L ~ BetaBinomial(N, mu k, (1 - mu) k) truncated to the
feasible range [max(0, N - cap_right), min(N, cap_left)] (cap = 4 x calendar hours), mu = sum_left h / sum_parent h.
kappa per split depth (4) or shared (1), maximum likelihood on 2005-2018 with real N, L and OOF mu; the setting
with the lower 2019-2020 NLL is kept. Writes b5_targets.npz (T2, T3 draws, h) and b5_targets.json (section 5)."""
import json
import os
import pickle

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from sklearn.ensemble import GradientBoostingRegressor

from b1.b3core import TopNet
from b1.b4_diag import blocks_of, scores
from b1.b4_prep import load
from b1.b4_tree import thr_formal, tree_sample
from b1.b4core import NBLK, SU
from b1.prep import OUT

NDRAW = 200


def gbr():
    return GradientBoostingRegressor(max_depth=2, n_estimators=300, learning_rate=0.05, subsample=0.8, random_state=0)


def fitpred(train, test):
    X = np.concatenate([blocks_of(q)[0] for q in train])
    y = np.concatenate([blocks_of(q)[1] / np.maximum(blocks_of(q)[2], 1) for q in train])
    m = gbr().fit(X, y)
    return [np.clip(m.predict(blocks_of(q)[0]), 1e-4, 1) * blocks_of(q)[2] for q in test], m


def splits():
    """tree splits as (left blocks, right blocks, depth)."""
    out = []

    def rec(a, n, dep):
        if n == 1:
            return
        la = (n + 1) // 2
        out.append((list(range(a, a + la)), list(range(a + la, a + n)), dep))
        rec(a, la, dep + 1)
        rec(a + la, n - la, dep + 1)
    rec(0, NBLK, 0)
    return out


SPL = splits()
NDEP = max(d for _, _, d in SPL) + 1


def bb_logpmf(k, N, a, b):
    return gammaln(N + 1) - gammaln(k + 1) - gammaln(N - k + 1) + gammaln(k + a) + gammaln(N - k + b) - gammaln(N + a + b) \
        - (gammaln(a) + gammaln(b) - gammaln(a + b))


def trunc_logpmf(L, N, mu, kap, lo, hi):
    """log P(L) under the beta-binomial truncated to [lo, hi]."""
    ks = np.arange(lo, hi + 1)
    lp = bb_logpmf(ks, N, mu * kap, (1 - mu) * kap)
    return bb_logpmf(L, N, mu * kap, (1 - mu) * kap) - np.logaddexp.reduce(lp)


def split_records(seqs, hs):
    """per year, per split: (N, L, mu, lo, hi, depth) with real N, L (= 4 x calm hours)."""
    rec = []
    for q, h in zip(seqs, hs):
        _, y, hrs = blocks_of(q)
        Tq = SU * y
        cap = SU * hrs
        for lb, rb, dep in SPL:
            N, L = int(Tq[lb + rb].sum()), int(Tq[lb].sum())
            mu = h[lb].sum() / h[lb + rb].sum()
            rec.append((N, L, float(np.clip(mu, 1e-4, 1 - 1e-4)), int(max(0, N - cap[rb].sum())), int(min(N, cap[lb].sum())), dep))
    return rec


def nll(rec, kap_of):
    return -float(np.mean([trunc_logpmf(L, N, mu, kap_of(dep), lo, hi) for N, L, mu, lo, hi, dep in rec]))


def fit_kappa(rec, deps):
    sel = [r for r in rec if r[5] in deps]
    f = lambda lk: nll(sel, lambda d: np.exp(lk))
    r = minimize_scalar(f, bounds=(np.log(1.), np.log(1e6)), method='bounded')
    return float(np.exp(r.x))


def sample_T3(S, h, cap, kap_of, rng, n):
    """S int, h (12,) predicted hours, cap (12,) max score per block -> (n, 12) integer targets."""
    T = np.zeros((n, NBLK), np.int64)
    q = [(list(range(NBLK)), np.full(n, S, np.int64))]
    # walk the same split order as splits()
    def rec(a, nb, N, dep):
        if nb == 1:
            T[:, a] = N
            return
        la = (nb + 1) // 2
        lb, rb = list(range(a, a + la)), list(range(a + la, a + nb))
        mu = np.clip(h[lb].sum() / h[lb + rb].sum(), 1e-4, 1 - 1e-4)
        k = kap_of(dep)
        L = np.zeros(n, np.int64)
        for i in range(n):
            lo, hi = int(max(0, N[i] - cap[rb].sum())), int(min(N[i], cap[lb].sum()))
            ks = np.arange(lo, hi + 1)
            lp = bb_logpmf(ks, N[i], mu * k, (1 - mu) * k)
            p = np.exp(lp - lp.max())
            L[i] = rng.choice(ks, p=p / p.sum())
        rec(a, la, L, dep + 1)
        rec(a + la, nb - la, N - L, dep + 1)
    rec(0, NBLK, np.full(n, S, np.int64), 0)
    return T


def largest_remainder(S, w):
    x = S * w / w.sum()
    f = np.floor(x).astype(np.int64)
    r = S - f.sum()
    f[np.argsort(-(x - f))[:r]] += 1
    return f


def main():
    d = load()
    tr, ho, ev = d['yr_tr'], d['yr_ho'], [d['ev'][Y] for Y in sorted(d['ev'])]
    yrs = sorted(d['ev'])
    # regression + out-of-fold
    oof = [fitpred([p for j, p in enumerate(tr) if j != i], [q])[0][0] for i, q in enumerate(tr)]
    (h_ho, h_ev), m = (lambda r: ((r[0][:2], r[0][2:]), r[1]))(fitpred(tr, ho + ev))
    res = dict(model='gbr depth 2, 300 trees, lr 0.05, subsample 0.8')
    # kappa
    rec_tr, rec_ho = split_records(tr, oof), split_records(ho, h_ho)
    kap_dep = {dep: fit_kappa(rec_tr, [dep]) for dep in range(NDEP)}
    kap_one = fit_kappa(rec_tr, list(range(NDEP)))
    nll_dep, nll_one = nll(rec_ho, lambda dd: kap_dep[dd]), nll(rec_ho, lambda dd: kap_one)
    choice = 'per_depth' if nll_dep < nll_one else 'shared'
    kap_of = (lambda dd: kap_dep[dd]) if choice == 'per_depth' else (lambda dd: kap_one)
    res['kappa'] = dict(per_depth=kap_dep, shared=kap_one, hold_nll_per_depth=nll_dep, hold_nll_shared=nll_one, chosen=choice,
                        train_nll_per_depth=nll(rec_tr, lambda dd: kap_dep[dd]), train_nll_shared=nll(rec_tr, lambda dd: kap_one))
    print('kappa', res['kappa'], flush=True)
    # residual std of the regression on holdout / OOF (hours)
    res['reg_resid_std_h'] = dict(holdout=float(np.std(np.concatenate([h - blocks_of(q)[1] for q, h in zip(ho, h_ho)]))),
                                  oof_train=float(np.std(np.concatenate([h - blocks_of(q)[1] for q, h in zip(tr, oof)]))),
                                  eval=float(np.std(np.concatenate([h - blocks_of(q)[1] for q, h in zip(ev, h_ev)]))))
    rng = np.random.default_rng(0)

    def targets(seqs, hs):
        T2, T3 = [], []
        for q, h in zip(seqs, hs):
            _, y, hrs = blocks_of(q)
            S = int(SU * y.sum())
            T2.append(largest_remainder(S, h))
            T3.append(sample_T3(S, h, (SU * hrs).astype(np.int64), kap_of, rng, NDRAW))
        return np.stack(T2), np.stack(T3)
    T2e, T3e = targets(ev, h_ev)
    T2h, T3h = targets(ho, h_ho)
    for nm, seqs, hs, T2, T3 in (('eval', ev, h_ev, T2e, T3e), ('holdout', ho, h_ho, T2h, T3h)):
        r = {}
        r['regression'] = scores(seqs, [h[None] for h in hs])
        r['T2'] = scores(seqs, [t[None] / SU for t in T2])
        r['T3_single'] = scores(seqs, [t / SU for t in T3])
        r['T3_mean200'] = scores(seqs, [t.mean(0)[None] / SU for t in T3])
        # calibration
        Hb = np.stack([blocks_of(q)[1] for q in seqs])
        lo50, hi50 = np.percentile(T3 / SU, 25, 1), np.percentile(T3 / SU, 75, 1)
        lo90, hi90 = np.percentile(T3 / SU, 5, 1), np.percentile(T3 / SU, 95, 1)
        pit = ((T3 / SU < Hb[:, None]).mean(1) + .5 * (T3 / SU == Hb[:, None]).mean(1)).ravel()
        Q = lambda X, ax: np.stack([X.take(range(3 * k, 3 * k + 3), axis=ax).sum(ax) for k in range(4)], ax)
        Hq, T3q = Q(Hb, 1), Q(T3 / SU, 2)
        r['calib'] = dict(cov50=float(((Hb >= lo50) & (Hb <= hi50)).mean()), cov90=float(((Hb >= lo90) & (Hb <= hi90)).mean()),
                          pit_hist=np.histogram(pit, bins=10, range=(0, 1))[0].tolist(),
                          quarter_cov50=float(((Hq >= np.percentile(T3q, 25, 1)) & (Hq <= np.percentile(T3q, 75, 1))).mean()),
                          quarter_cov90=float(((Hq >= np.percentile(T3q, 5, 1)) & (Hq <= np.percentile(T3q, 95, 1))).mean()))
        sd = (T3 / SU).std(1)
        r['spread'] = dict(T3_std_h=float(sd.mean()), T3_std_rel=float((sd / np.maximum((T3 / SU).mean(1), 1)).mean()))
        r['sum_exact'] = bool(all((t.sum(-1) == int(SU * blocks_of(q)[1].sum())).all() for t, q in zip(T3, seqs)) and
                              all(t.sum() == int(SU * blocks_of(q)[1].sum()) for t, q in zip(T2, seqs)))
        res[nm] = r
        for k, v in r.items():
            print(nm, k, v if not isinstance(v, dict) else {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()}, flush=True)
    # side by side (eval): diag rows
    if os.path.exists(f'{OUT}/b4_diag.json'):
        D = json.load(open(f'{OUT}/b4_diag.json'))
        res['side'] = {k: {kk: D[k][kk] for kk in ('rmse_h', 'rmse_rel', 'r2', 'mon_rms_pp')} for k in D if k != 'realised'}
    np.savez(f'{OUT}/b5_targets.npz', years=np.array(yrs), T2=T2e, T3=T3e, h=np.stack(h_ev), T2_ho=T2h, T3_ho=T3h)
    json.dump(res, open(f'{OUT}/b5_targets.json', 'w'), indent=1, ensure_ascii=False, default=float)


if __name__ == '__main__':
    main()
