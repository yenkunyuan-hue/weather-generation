"""B10 follow-up diagnostics from existing samples (no new generation).

3. per day: n_L (3 h segments < CALM) vs the day mean m_d, 5 bins of m_d: mean / p10 / p90 of n_L; share of days with
   m_d > 5.5 and n_L >= 4 -- real (21 years, and 2021-25), VS-t (3 seeds), B10 oracle-S (v_min = 0), B9 oracle-t
4. P3's low tail of day means: share of days with m_d < 1.0 (real 21 years vs P3 3 seeds), season, m6 / s6 of the 6-d segment
   (given quantities of the source year), z = (m_d - m6) / s6
python -m b1.b10_x6   -> b1/out/b10_x6.json
"""
import json
import os

import numpy as np

from b1.core import CALM
from b1.prep import OUT

EDGES = [0, 3.0, CALM, 5.5, 7.0, 99]
LAB = ['<3', '3-4.47', '4.47-5.5', '5.5-7', '>=7']
SEAS = {12: 'DJF', 1: 'DJF', 2: 'DJF', 3: 'MAM', 4: 'MAM', 5: 'MAM', 6: 'JJA', 7: 'JJA', 8: 'JJA', 9: 'SON', 10: 'SON', 11: 'SON'}


def nl_md(V3s):
    md, nl = [], []
    for v in V3s:
        x = v[:len(v) // 8 * 8].reshape(-1, 8)
        md.append(x.mean(1))
        nl.append((x < CALM).sum(1))
    md, nl = np.concatenate(md), np.concatenate(nl)
    out = {}
    for a, b, lab in zip(EDGES[:-1], EDGES[1:], LAB):
        s = (md >= a) & (md < b)
        x = nl[s]
        out[lab] = dict(n=int(s.sum()), share=float(s.mean()), mean=float(x.mean()) if len(x) else None,
                        p10=float(np.percentile(x, 10)) if len(x) else None, p90=float(np.percentile(x, 90)) if len(x) else None)
    out['md>5.5 & nL>=4'] = float(((md > 5.5) & (nl >= 4)).mean())
    out['md>5.5 & nL>=4 | md>5.5'] = float(((md > 5.5) & (nl >= 4)).sum() / max((md > 5.5).sum(), 1))
    return out


def months_of(t0, nd):
    return ((np.datetime64(t0, 'D') + np.arange(nd)).astype('datetime64[M]').astype(np.int64) % 12 + 1)


def low_tail(days, segs, thr=1.0):
    """days: list of (md (nd,), months (nd,), m6 (n6,), s6 (n6,))."""
    md_all, mo, m6d, s6d = [], [], [], []
    for md, m, m6, s6 in days:
        nd = len(md)
        j = np.minimum(np.arange(nd) // 6, len(m6) - 1)
        md_all.append(md), mo.append(m), m6d.append(m6[j]), s6d.append(s6[j])
    md, mo, m6d, s6d = map(np.concatenate, (md_all, mo, m6d, s6d))
    s = md < thr
    z = (md - m6d) / np.maximum(s6d, .05)
    seas = {k: float(np.mean([SEAS[int(x)] == k for x in mo[s]])) if s.any() else None for k in ('DJF', 'MAM', 'JJA', 'SON')}
    q = lambda x: dict(p10=float(np.percentile(x, 10)), p50=float(np.median(x)), p90=float(np.percentile(x, 90))) if len(x) else None
    return dict(n_days=int(len(md)), n_low=int(s.sum()), share=float(s.mean()), season=seas, m6=q(m6d[s]), s6=q(s6d[s]), z=q(z[s]),
                md=q(md[s]), all_m6=q(m6d), all_s6=q(s6d), z_all_p01=float(np.percentile(z, .1)))


def main():
    from b1.b4_prep import load
    D = load()
    yrs = D['yr_tr_years'] + [2019, 2020] + sorted(D['ev'])
    allq = D['yr_tr'] + D['yr_ho'] + [D['ev'][Y] for Y in sorted(D['ev'])]
    evq = [D['ev'][Y] for Y in sorted(D['ev'])]
    R = {}
    R['3'] = {'real 21 yr': nl_md([q['h'][3]['V'][:q['ndays'] * 8] for q in allq]),
              'real 2021-25': nl_md([q['h'][3]['V'][:q['ndays'] * 8] for q in evq])}
    src = {'VS-t': [f'{OUT}/b9_eval/VS-t_s{s}.npz' for s in (1, 2, 3)], 'B10 oracle-S': [f'{OUT}/b10_oracle/S_cell.npz'],
           'B9 oracle-t': [f'{OUT}/b9_oracle/t.npz']}
    if os.path.exists(f'{OUT}/b9_oracle/St.npz'):
        src['oracle-S-t'] = [f'{OUT}/b9_oracle/St.npz']
    for nm, ps in {'P3': [f'{OUT}/b7_eval/P3_s{s}.npz' for s in (1, 2, 3)],
                   'P3-K': [f'{OUT}/b10_eval/P3-K_s{s}.npz' for s in (1, 2, 3)],
                   'oracle-S-t2': [f'{OUT}/b9_oracle/St2.npz'],
                   'TS-t': [f'{OUT}/b9_eval/TS-t_s{s}.npz' for s in (1, 2, 3)],
                   'VS-t2': [f'{OUT}/b9_eval/VS-t2_s{s}.npz' for s in (1, 2, 3)],
                   'TS-t2': [f'{OUT}/b9_eval/TS-t2_s{s}.npz' for s in (1, 2, 3)],
                   **{c: [f'{OUT}/b9_eval/{c}_s{s}.npz' for s in (1, 2, 3)] for c in ('b11T7', 'b11T14', 'b11VO14')}}.items():
        if all(os.path.exists(p) for p in ps):
            src[nm] = ps
    for nm, ps in src.items():
        V3s = []
        for f in ps:
            Z = np.load(f)
            ns = int(Z['nsamp'])
            V3s += [Z['V3'][k][:int(Z['ndays'][k // ns]) * 8] for k in range(len(Z['V3']))]
        R['3'][nm] = nl_md(V3s)
    # 4. low tail
    real = []
    for q in allq:
        nd = q['ndays']
        real.append((q['h'][3]['V'][:nd * 8].reshape(-1, 8).mean(1), months_of(q['t0'], nd), q['h'][144]['V'], q['given'][:, 0]))
    def gen_of(fs):
      gen = []
      for f in fs:
        Z = np.load(f)
        ns = int(Z['nsamp'])
        for k in range(len(Z['V24'])):
            q = evq[k // ns]
            nd = q['ndays']
            gen.append((Z['V24'][k][:nd].astype(float), months_of(q['t0'], nd), q['h'][144]['V'], q['given'][:, 0]))
      return gen
    R['4'] = {'real 21 yr': low_tail(real, None), 'real 2021-25': low_tail(real[-5:], None),
              'P3': low_tail(gen_of([f'{OUT}/b7_eval/P3_s{s}.npz' for s in (1, 2, 3)]), None),
              'P3-K': low_tail(gen_of([f'{OUT}/b10_eval/P3-K_s{s}.npz' for s in (1, 2, 3)]), None)}
    R['4']['real_years'] = yrs
    json.dump(R, open(f'{OUT}/b10_x6.json', 'w'), indent=1)
    for nm, r in R['3'].items():
        print('3', nm, {k: ({a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()} if isinstance(v, dict) else round(v, 4))
                        for k, v in r.items()})
    for nm in ('real 21 yr', 'real 2021-25', 'P3', 'P3-K'):
        print('4', nm, json.dumps(R['4'][nm]))


if __name__ == '__main__':
    main()
