"""B7 section 6.1 (fair per-year metrics) and 6.2 (step ratio by boundary type), CPU, from the hourly npz of a column.

6.1  per year (real calendar year or synthetic year): max hourly |dv|, max 3 h |d| (3 h means), longest lull (h, v < CALM),
     number of lulls >= 48 h, share of calm hours in lulls >= 24 / 48 / 72 h, longest run of low-wind days (day mean < q20).
     real: all 21 years 2005-2025 (median, min-max) and the 5 evaluation years; generated: median, p5-p95 over the column's
     synthetic years; paired: rank of the real value among the 8 synthetic years of its source year (= # synthetic below real).
6.2  step ratio = mean |dv| over the hour pairs straddling a boundary of one type / mean |dv| over all pairs.
     types: 6 d, 3 d, 1 d, 12 h, 6 h, 3 h (exactly that type, not a coarser one; hour index from the year start, UTC).
     columns: real hourly; generated skeleton (3 h means, |diff of adjacent 3 h means| / its overall mean, needs V3 in the npz);
     generated hourly after DF3.

python -m b1.b7_diag NPZ[,NPZ...] [NAME]     (several npz = seeds of one column, pooled)  -> b1/out/b7_diag_{NAME}.json
"""
import json
import os
import sys

import numpy as np

from b1.core import CALM
from b1.evaluate import runs
from b1.prep import OUT

TYPES = [('6d', 144), ('3d', 72), ('1d', 24), ('12h', 12), ('6h', 6), ('3h', 3)]
KEYS = ['dv_max', 'd3_max', 'lull_max', 'n_lull48', 'calm_in24', 'calm_in48', 'calm_in72', 'lowday_run_max']


def year_metrics(v, nd, q20, V3=None):
    x = v[:nd * 24].astype(np.float64)
    V3 = x.reshape(-1, 3).mean(1) if V3 is None else V3[:nd * 8].astype(np.float64)
    s, e = runs(x < CALM)
    ln = e - s
    tot = max(ln.sum(), 1)
    s2, e2 = runs(x.reshape(-1, 24).mean(1) < q20)
    return dict(dv_max=float(np.abs(np.diff(x)).max()), d3_max=float(np.abs(np.diff(V3)).max()),
                lull_max=float(ln.max() if len(ln) else 0), n_lull48=float((ln >= 48).sum()),
                calm_in24=float(ln[ln >= 24].sum() / tot), calm_in48=float(ln[ln >= 48].sum() / tot), calm_in72=float(ln[ln >= 72].sum() / tot),
                lowday_run_max=float((e2 - s2).max() if len(s2) else 0))


def boundary_type(t):
    """t (hour index of the second hour of the pair) -> type index or -1."""
    out = np.full(len(t), -1)
    for k in range(len(TYPES) - 1, -1, -1):
        out[t % TYPES[k][1] == 0] = k
    return out


def step_ratios(series, nds, res=1):
    """series: list of 1-D arrays at resolution res hours -> {type: ratio}."""
    num, cnt = np.zeros(len(TYPES)), np.zeros(len(TYPES))
    tot, n = 0., 0
    for x, nd in zip(series, nds):
        x = x[:nd * 24 // res].astype(np.float64)
        d = np.abs(np.diff(x))
        t = (np.arange(1, len(x))) * res
        ty = boundary_type(t)
        for k in range(len(TYPES)):
            m = ty == k
            num[k] += d[m].sum()
            cnt[k] += m.sum()
        tot += d.sum()
        n += len(d)
    base = tot / n
    return {TYPES[k][0]: float(num[k] / max(cnt[k], 1) / base) for k in range(len(TYPES)) if cnt[k] > 0}


def summ(vals):
    a = np.asarray(vals, float)
    return dict(median=float(np.median(a)), p5=float(np.percentile(a, 5)), p95=float(np.percentile(a, 95)),
                min=float(a.min()), max=float(a.max()), mean=float(a.mean()), n=int(len(a)))


def real_part(q20):
    from b1.b4_prep import load
    D = load()
    allyrs = {}
    for q in D['yr_tr'] + D['yr_ho']:
        allyrs[int(str(q['t0'])[:4])] = q
    for Y, q in D['ev'].items():
        allyrs[int(Y)] = q
    per = {Y: year_metrics(q['v'], q['ndays'], q20, q['h'][3]['V']) for Y, q in sorted(allyrs.items())}
    R = dict(years=sorted(per), all21={k: summ([per[Y][k] for Y in per]) for k in KEYS},
             eval5={k: {str(Y): per[Y][k] for Y in per if Y >= 2021} for k in KEYS})
    ev = [allyrs[Y] for Y in sorted(allyrs) if Y >= 2021]
    R['step_hourly'] = step_ratios([q['v'] for q in ev], [q['ndays'] for q in ev])
    R['step_3h'] = step_ratios([q['h'][3]['V'] for q in ev], [q['ndays'] for q in ev], 3)
    R['step_hourly_all21'] = step_ratios([allyrs[Y]['v'] for Y in sorted(allyrs)], [allyrs[Y]['ndays'] for Y in sorted(allyrs)])
    return R, per


def gen_part(files, q20, real_per):
    Vs, V3s, nds, src = [], [], [], []
    for f in files:
        Z = np.load(f)
        ns, yrs, nd = int(Z['nsamp']), [int(y) for y in Z['years']], Z['ndays']
        for k in range(len(Z['v'])):
            yi = k // ns
            Vs.append(Z['v'][k]), nds.append(int(nd[yi])), src.append(yrs[yi])
            V3s.append(Z['V3'][k] if 'V3' in Z.files else None)
    per = [year_metrics(v, nd, q20, V3) for v, nd, V3 in zip(Vs, nds, V3s)]
    R = dict(n_years=len(per), files=[os.path.basename(f) for f in files], gen={k: summ([p[k] for p in per]) for k in KEYS})
    rank = {}
    for Y in sorted(set(src)):
        idx = [i for i, s in enumerate(src) if s == Y]
        rank[str(Y)] = {k: int(sum(per[i][k] < real_per[Y][k] for i in idx)) for k in KEYS}
        rank[str(Y)]['n_synth'] = len(idx)
    R['rank_real_among_synth'] = rank
    R['step_hourly'] = step_ratios(Vs, nds)
    if all(x is not None for x in V3s):
        R['step_skeleton_3h'] = step_ratios(V3s, nds, 3)
    else:
        R['step_skeleton_3h'] = step_ratios([v[:len(v) // 3 * 3].reshape(-1, 3).mean(1) for v in Vs], nds, 3)
        R['step_skeleton_note'] = 'no V3 in npz: 3 h means of the hourly series (identical to the skeleton only if DF3 keeps 3 h means)'
    return R


def main():
    files = sys.argv[1].split(',')
    name = sys.argv[2] if len(sys.argv) > 2 else os.path.basename(files[0]).replace('.npz', '')
    st = json.load(open(f'{OUT}/b7_site_stats.json'))
    real, per = real_part(st['q20'])
    R = dict(q20=st['q20'], real=real, col=gen_part(files, st['q20'], per))
    json.dump(R, open(f'{OUT}/b7_diag_{name}.json', 'w'), indent=1)
    g, r = R['col']['gen'], real['all21']
    print(name, 'n_years', R['col']['n_years'])
    for k in KEYS:
        print(f'  {k:15s} real21 med {r[k]["median"]:.3f} [{r[k]["min"]:.3f}, {r[k]["max"]:.3f}]  eval5', real['eval5'][k],
              f'| gen med {g[k]["median"]:.3f} [p5 {g[k]["p5"]:.3f}, p95 {g[k]["p95"]:.3f}]')
    print('  rank', R['col']['rank_real_among_synth'])
    print('  step real hourly', real['step_hourly'], '\n  step real 3h', real['step_3h'],
          '\n  step gen skeleton', R['col']['step_skeleton_3h'], '\n  step gen hourly', R['col']['step_hourly'])


if __name__ == '__main__':
    main()
