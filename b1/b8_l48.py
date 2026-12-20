"""B8 sections 1-2 (CPU): the long-lull quantity L48 on the 3 h skeleton, and the standard-1 targets from the given quantities.

L48_b  = number of 3 h segments of month block b that belong to a run of >= 16 consecutive calm 3 h segments (3 h mean < CALM);
         runs may cross 6-d / block boundaries, a segment counts in its own block, runs are cut at the year ends.
         L24 (run >= 8) and L72 (run >= 24) for reports.
1. real 21 years: skeleton L48 year total (x 3 h) vs hourly calm hours in lulls >= 48 h (correlation, ratio).
2. model of L48_b from the given quantities: B5 inputs (b4_diag.blocks_of, 16 per block) + annual calm hours + T2 block target
   (hours). Train 2005-2018 (T2 of train years from a leave-one-year-out B5 regression, so no leak), choose on the holdout
   2019-2020 among {gbr depth 2, ridge} x {one-stage, two-stage (P(L48 > 0) x E[L48 | > 0])}; eps_L = out-of-fold
   (leave-one-year-out) residual RMSE of the chosen model. Reports on eval 2021-2025 and holdout + P3 (B7 samples) side by side.
python -m b1.b8_l48     -> b1/out/b8_l48.json, b1/out/b8_l48.pkl (model, eps_L, T_L for the eval / holdout years)
"""
import json
import pickle
import sys

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from b1.b4_diag import blocks_of
from b1.b4core import BSEG, NBLK, SU
from b1.b5_targets import fitpred, largest_remainder
from b1.core import CALM
from b1.evaluate import runs
from b1.prep import OUT

B3 = BSEG * 48                     # block edges in 3 h segments


def long_mask(V3, nd, L=16):
    """bool per 3 h segment (calendar part only): belongs to a calm run of >= L segments."""
    x = V3[:nd * 8] < CALM
    s, e = runs(x)
    m = np.zeros(len(x), bool)
    for a, b in zip(s, e):
        if b - a >= L:
            m[a:b] = True
    return m


def block_L(V3, nd, L=16):
    m = long_mask(V3, nd, L)
    return np.array([m[B3[b]:min(B3[b + 1], len(m))].sum() for b in range(NBLK)], float)


def hourly_long(v, nd, L=48):
    x = v[:nd * 24] < CALM
    s, e = runs(x)
    ln = e - s
    return float(ln[ln >= L].sum())


def feats(q, T2b):
    X, y, hrs = blocks_of(q)
    ann = np.full((NBLK, 1), y.sum())
    return np.concatenate([X, ann, T2b[:, None] / SU], 1)


def t2_of(seqs, hs):
    return [largest_remainder(int(SU * blocks_of(q)[1].sum()), h) for q, h in zip(seqs, hs)]


def models():
    return {'gbr': (lambda: GradientBoostingRegressor(max_depth=2, n_estimators=300, learning_rate=0.05, subsample=0.8, random_state=0),
                    lambda: GradientBoostingClassifier(max_depth=2, n_estimators=300, learning_rate=0.05, subsample=0.8, random_state=0)),
            'ridge': (lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
                      lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)))}


class L48Model:
    def __init__(self, kind, stage):
        self.kind, self.stage = kind, stage

    def fit(self, X, y):
        reg, cls = models()[self.kind]
        if self.stage == 1:
            self.r = reg().fit(X, y)
        else:
            pos = y > 0
            self.c = cls().fit(X, pos.astype(int)) if 0 < pos.mean() < 1 else None
            self.p0 = pos.mean()
            self.r = reg().fit(X[pos], y[pos])
        return self

    def p_pos(self, X):
        if self.stage == 1:
            return None
        return self.c.predict_proba(X)[:, 1] if self.c is not None else np.full(len(X), self.p0)

    def predict(self, X):
        if self.stage == 1:
            return np.clip(self.r.predict(X), 0, 240)
        return np.clip(self.p_pos(X) * np.clip(self.r.predict(X), 0, 240), 0, 240)


def auc(s, y):
    from scipy.stats import rankdata
    y = np.asarray(y, bool)
    if y.all() or (~y).all():
        return float('nan')
    rk = rankdata(s)
    return float((rk[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def score(P, Y, S=None, nyears=None):
    e = P - Y
    r = dict(rmse=float(np.sqrt((e ** 2).mean())), bias=float(e.mean()), r2=float(1 - (e ** 2).sum() / ((Y - Y.mean()) ** 2).sum()),
             auc_pos=auc(P if S is None else S, Y > 0))
    if nyears:
        Pa, Ya = P.reshape(nyears, -1).sum(1), Y.reshape(nyears, -1).sum(1)
        r.update(year_total_bias=float((Pa - Ya).mean()), year_total_ratio=float(Pa.sum() / max(Ya.sum(), 1)))
    return r


def main():
    from b1.b4_prep import load
    D = load()
    tr, ho, ev = D['yr_tr'], D['yr_ho'], [D['ev'][Y] for Y in sorted(D['ev'])]
    yrs_ev = sorted(D['ev'])
    allq = tr + ho + ev
    R = {}
    # ---------------- section 1
    sk, hr, pr = [], [], []
    for q in allq:
        nd = q['ndays']
        sk.append(3 * block_L(q['h'][3]['V'], nd).sum())
        hr.append(hourly_long(q['v'], nd))
    sk, hr = np.array(sk), np.array(hr)
    R['sec1'] = dict(years=[int(str(q['t0'])[:4]) for q in allq], skel_L48_hours=sk.tolist(), hourly_calm_in_ge48=hr.tolist(),
                     corr=float(np.corrcoef(sk, hr)[0, 1]), ratio_hourly_over_skel=float(hr.sum() / sk.sum()),
                     ratio_per_year_median=float(np.median(hr / np.maximum(sk, 1))),
                     spearman=float(np.corrcoef(np.argsort(np.argsort(sk)), np.argsort(np.argsort(hr)))[0, 1]))
    print('sec1 corr', round(R['sec1']['corr'], 3), 'spearman', round(R['sec1']['spearman'], 3), 'hourly/skel', round(R['sec1']['ratio_hourly_over_skel'], 3), flush=True)
    for Y, a, b in zip(R['sec1']['years'], sk, hr):
        print(f'   {Y} skel L48 {a:6.0f} h   hourly calm in >=48h {b:6.0f} h', flush=True)
    # ---------------- section 2
    oof_h = [fitpred([p for j, p in enumerate(tr) if j != i], [q])[0][0] for i, q in enumerate(tr)]
    (h_all, _) = fitpred(tr, ho + ev)
    T2 = {'tr': t2_of(tr, oof_h), 'ho': t2_of(ho, h_all[:2]), 'ev': t2_of(ev, h_all[2:])}
    Zt = np.load(f'{OUT}/b5_targets.npz')
    R['T2_matches_b5'] = bool(np.array_equal(np.stack(T2['ev']), Zt['T2']))
    Xs = {k: np.concatenate([feats(q, t) for q, t in zip(s, T2[k])]) for k, s in (('tr', tr), ('ho', ho), ('ev', ev))}
    Ys = {k: np.concatenate([block_L(q['h'][3]['V'], q['ndays']) for q in s]) for k, s in (('tr', tr), ('ho', ho), ('ev', ev))}
    print('L48>0 share train', round(float((Ys['tr'] > 0).mean()), 3), 'mean', round(float(Ys['tr'].mean()), 2), flush=True)
    cands = {}
    for kind in ('gbr', 'ridge'):
        for stage in (1, 2):
            m = L48Model(kind, stage).fit(Xs['tr'], Ys['tr'])
            P = m.predict(Xs['ho'])
            cands[(kind, stage)] = (score(P, Ys['ho'], m.p_pos(Xs['ho']), 2), m)
            print('cand', kind, stage, 'holdout', {k: round(v, 3) for k, v in cands[(kind, stage)][0].items()}, flush=True)
    best = min(cands, key=lambda k: cands[k][0]['rmse'])
    kind, stage = best
    m = cands[best][1]
    # out-of-fold residual RMSE (leave-one-year-out on train) -> eps_L
    oofP = []
    for i in range(len(tr)):
        idx = [j for j in range(len(tr)) if j != i]
        Xi = np.concatenate([feats(tr[j], T2['tr'][j]) for j in idx])
        yi = np.concatenate([block_L(tr[j]['h'][3]['V'], tr[j]['ndays']) for j in idx])
        oofP.append(L48Model(kind, stage).fit(Xi, yi).predict(feats(tr[i], T2['tr'][i])))
    oofP = np.concatenate(oofP)
    eps = float(np.sqrt(((oofP - Ys['tr']) ** 2).mean()))
    R['sec2'] = dict(candidates={f'{k}_{s}': v[0] for (k, s), v in cands.items()}, chosen=dict(kind=kind, stage=stage),
                     eps_L_segments=eps, eps_L_hours=3 * eps, oof_train=score(oofP, Ys['tr'], None, len(tr)),
                     holdout=score(m.predict(Xs['ho']), Ys['ho'], m.p_pos(Xs['ho']), 2),
                     eval=score(m.predict(Xs['ev']), Ys['ev'], m.p_pos(Xs['ev']), 5),
                     real_block_mean=dict(train=float(Ys['tr'].mean()), holdout=float(Ys['ho'].mean()), eval=float(Ys['ev'].mean())))
    # P3 (B7 samples, 3 seeds) side by side, same per-block quantity
    P3 = []
    for s in (1, 2, 3):
        Z = np.load(f'{OUT}/b7_eval/P3_s{s}.npz')
        ns = int(Z['nsamp'])
        for k in range(len(Z['v'])):
            P3.append(block_L(Z['V3'][k], int(Z['ndays'][k // ns])))
    P3 = np.stack(P3)                                        # (120, 12): seed-major, year, sample
    Yev = Ys['ev'].reshape(5, NBLK)
    Yrep = np.concatenate([np.repeat(Yev, ns, 0) for _ in range(3)])
    R['sec2']['P3_vs_real_eval'] = score(P3.ravel(), Yrep.ravel(), None, len(P3))
    R['sec2']['P3_block_mean'] = float(P3.mean())
    Tev, Tho = m.predict(Xs['ev']).reshape(5, NBLK), m.predict(Xs['ho']).reshape(2, NBLK)
    for nm in ('holdout', 'eval'):
        print(nm, {k: round(v, 3) for k, v in R['sec2'][nm].items()}, flush=True)
    print('P3 vs real (eval)', {k: round(v, 3) for k, v in R['sec2']['P3_vs_real_eval'].items()}, flush=True)
    print('chosen', kind, stage, 'eps_L', round(eps, 2), 'segments =', round(3 * eps, 1), 'h', flush=True)
    pickle.dump(dict(model=m, kind=kind, stage=stage, eps_L=eps, years_ev=yrs_ev, T_ev=Tev, T_ho=Tho, T2=T2,
                     feats='blocks_of + annual calm h + T2_b/SU'), open(f'{OUT}/b8_l48.pkl', 'wb'))
    json.dump(R, open(f'{OUT}/b8_l48.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
