"""Lag-1 correlation of daily mean wind: pairs inside a 6-d segment vs pairs crossing a 6-d boundary.
Real (train calendar years 2005-2018 = the B3 sources, and eval years 2021-2025), B3 unconstrained samples (b4_qdata, 200 years,
skeleton 1-d means), and real with the 6 days shuffled inside each segment (200 shuffles per year)."""
import json
import numpy as np
from b1.b4_prep import load
from b1.prep import OUT


def pairs(d, nd):
    """d: daily means (days,), nd: calendar days. Returns within (x,y) and cross (x,y) arrays."""
    d = d[:nd // 6 * 6]                                   # whole segments only
    i = np.arange(len(d) - 1)
    cross = (i + 1) % 6 == 0
    return (d[i[~cross]], d[i[~cross] + 1]), (d[i[cross]], d[i[cross] + 1])


def anom(d, nd, w=31):
    x = d[:nd]
    k = np.ones(w) / w
    pad = np.concatenate([x[w // 2:0:-1], x, x[-2:-w // 2 - 2:-1]])
    return x - np.convolve(pad, k, 'valid')[:nd]


def corr(P):
    return float(np.corrcoef(P[0], P[1])[0, 1])


def stats(years_daily, tag, raw=True):
    """years_daily: list of (daily, nd). per-year correlation mean, and pooled."""
    out = {}
    for kind in ('raw', 'anom31'):
        W, C, pw, pc = [], [], [[], []], [[], []]
        for d, nd in years_daily:
            x = d[:nd] if kind == 'raw' else anom(d, nd)
            w, c = pairs(x, nd)
            W.append(corr(w)), C.append(corr(c))
            for a in range(2):
                pw[a].append(w[a]), pc[a].append(c[a])
        pw = [np.concatenate(a) for a in pw]
        pc = [np.concatenate(a) for a in pc]
        out[kind] = dict(within_mean=float(np.mean(W)), cross_mean=float(np.mean(C)), within_pooled=corr(pw), cross_pooled=corr(pc),
                         n_within=len(pw[0]), n_cross=len(pc[0]), within_per_year=W, cross_per_year=C)
    return out


def main():
    D = load()
    rng = np.random.default_rng(0)
    tr = D['yr_tr']
    real_tr = [(q['v'][:q['ndays'] * 24].reshape(-1, 24).mean(1), q['ndays']) for q in tr]
    real_ev = [(q['v'][:q['ndays'] * 24].reshape(-1, 24).mean(1), q['ndays']) for q in (D['ev'][Y] for Y in (2021, 2022, 2023, 2024, 2025))]
    Z = np.load(f'{OUT}/b4_qdata.npz')
    b3 = [(Z['V24'][k], tr[i]['ndays']) for k, i in enumerate(Z['year_idx'])]
    R = dict(real_train=stats(real_tr, 'tr'), real_eval=stats(real_ev, 'ev'), B3=stats(b3, 'b3'))
    # sanity: B3 skeleton daily mean vs hourly mean is not available; check real hourly-mean == skeleton V24 for real
    R['check_real_V24_vs_hourly'] = float(np.abs(tr[0]['h'][24]['V'][:tr[0]['ndays']] - real_tr[0][0]).max())
    for nm, src in (('shuffle_train', real_tr), ('shuffle_eval', real_ev)):
        res = {'raw': ([], []), 'anom31': ([], [])}
        for s in range(200):
            sh = []
            for d, nd in src:
                x = d.copy()
                n6 = nd // 6
                seg = x[:n6 * 6].reshape(n6, 6)
                seg = np.take_along_axis(seg, rng.permuted(np.tile(np.arange(6), (n6, 1)), axis=1), 1)
                x[:n6 * 6] = seg.ravel()
                sh.append((x, nd))
            S = stats(sh, nm)
            for k in res:
                res[k][0].append(S[k]['within_mean']), res[k][1].append(S[k]['cross_mean'])
        R[nm] = {k: dict(within_mean=float(np.mean(a)), within_p5_p95=[float(np.percentile(a, 5)), float(np.percentile(a, 95))],
                         cross_mean=float(np.mean(b)), cross_p5_p95=[float(np.percentile(b, 5)), float(np.percentile(b, 95))])
                 for k, (a, b) in res.items()}
    json.dump(R, open(f'{OUT}/b5_lag1.json', 'w'), indent=1)
    for k, v in R.items():
        if isinstance(v, dict):
            print(k, {kk: {a: (round(b, 3) if isinstance(b, float) else b) for a, b in vv.items() if not a.endswith('per_year')} for kk, vv in v.items()})
        else:
            print(k, v)


if __name__ == '__main__':
    main()
