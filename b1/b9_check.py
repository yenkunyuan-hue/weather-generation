"""B9 section 2 (CPU, real data + B7 P3 samples only).
2.1 discrete hazard h(d) = P(run ends after d | run has lasted d), low (calm) and high runs, skeleton (3 h means, d in segments 1..32)
    and hourly (d in hours 1..96); real 21 years vs P3 (3 seeds x 40). Runs touching the series start are left-truncated -> dropped;
    runs touching the end are right-censored (at risk, never 'ended'). Survival S(d) = prod (1 - h). Plot log-log.
2.2 real blocks: M_b (low 3 h segments) vs calm quarter-hours of the block (hourly calm x SU): corr, residual std given M_b.
2.3 DJF calm, eval 2021-2025: T2 target (block target spread pro rata over the block's hours), real, P3 generated.
python -m b1.b9_check -> b1/out/b9_check.json, b1/out/b9_hazard.png
"""
import json

import numpy as np

from b1.b4_diag import blocks_of
from b1.b4core import BSEG, NBLK, SU
from b1.core import CALM
from b1.evaluate import runs
from b1.prep import OUT


def hazard(series_list, which, dmax):
    """series_list: list of bool arrays (True = low). which: 1 low runs, 0 high runs."""
    ends, risk = np.zeros(dmax + 1), np.zeros(dmax + 1)
    lens = []
    for x in series_list:
        x = np.asarray(x).astype(bool).ravel()
        y = x if which else ~x
        s, e = runs(y)
        n = len(y)
        for a, b in zip(s, e):
            if a == 0:
                continue
            L = b - a
            cens = b == n
            if not cens:
                lens.append(L)
            Lc = min(L, dmax)
            risk[1:Lc + 1] += 1
            if not cens and L <= dmax:
                ends[L] += 1
    h = np.where(risk > 0, ends / np.maximum(risk, 1), np.nan)
    surv = np.cumprod(1 - np.nan_to_num(h[1:]))
    return dict(h=h[1:].tolist(), risk=risk[1:].tolist(), surv=surv.tolist(),
                len_q=[float(np.percentile(lens, p)) for p in (50, 90, 99)] + [float(np.max(lens))], n=len(lens))


def main():
    from b1.b4_prep import load
    D = load()
    tr, ho, ev = D['yr_tr'], D['yr_ho'], [D['ev'][Y] for Y in sorted(D['ev'])]
    allq = tr + ho + ev
    R = {}
    rs = [q['h'][3]['V'][:q['ndays'] * 8] < CALM for q in allq]
    rh = [q['v'][:q['ndays'] * 24] < CALM for q in allq]
    ps, ph = [], []
    for s in (1, 2, 3):
        Z = np.load(f'{OUT}/b7_eval/P3_s{s}.npz')
        ns = int(Z['nsamp'])
        for k in range(len(Z['v'])):
            nd = int(Z['ndays'][k // ns])
            ps.append(Z['V3'][k][:nd * 8] < CALM)
            ph.append(Z['v'][k][:nd * 24] < CALM)
    R['hazard'] = {}
    for nm, sl, dmax in (('real_skel', rs, 32), ('P3_skel', ps, 32), ('real_hour', rh, 96), ('P3_hour', ph, 96)):
        R['hazard'][nm] = {w: hazard(sl, i, dmax) for w, i in (('low', 1), ('high', 0))}
    # shape summary: fit log h(d) = a + b log d on d where risk >= 30 (low runs, skeleton & hourly), slope b < 0 -> decreasing
    for nm in R['hazard']:
        for w in ('low', 'high'):
            H = R['hazard'][nm][w]
            h, r = np.array(H['h']), np.array(H['risk'])
            d = np.arange(1, len(h) + 1)
            ok = (r >= 30) & (h > 0)
            b, a = np.polyfit(np.log(d[ok]), np.log(h[ok]), 1, w=np.sqrt(r[ok]))
            H['loglog_slope'] = float(b)
            print(f'{nm:10s} {w:4s} runs {H["n"]:6d} len p50/p90/p99/max {H["len_q"]}  slope log h vs log d {b:+.3f}', flush=True)
    for nm in ('skel', 'hour'):
        for w in ('low', 'high'):
            dd = [1, 2, 4, 8, 12, 16, 24, 32] if nm == 'skel' else [1, 3, 6, 12, 24, 36, 48, 72, 96]
            hr, hp = R['hazard'][f'real_{nm}'][w]['h'], R['hazard'][f'P3_{nm}'][w]['h']
            sr, sp = R['hazard'][f'real_{nm}'][w]['surv'], R['hazard'][f'P3_{nm}'][w]['surv']
            print(f' {nm} {w}: d   ' + ' '.join(f'{d:6d}' for d in dd))
            print(f'   h real     ' + ' '.join(f'{hr[d-1]:6.3f}' for d in dd))
            print(f'   h P3       ' + ' '.join(f'{hp[d-1]:6.3f}' for d in dd))
            print(f'   S real     ' + ' '.join(f'{sr[d-1]:6.3f}' for d in dd))
            print(f'   S P3       ' + ' '.join(f'{sp[d-1]:6.3f}' for d in dd), flush=True)
    # ---- 2.2
    M, C = [], []
    for q in allq:
        nd = q['ndays']
        c3 = q['h'][3]['V'][:nd * 8] < CALM
        _, y, _ = blocks_of(q)
        for b in range(NBLK):
            M.append(c3[BSEG[b] * 48:BSEG[b + 1] * 48].sum())
            C.append(y[b] * SU)
    M, C = np.array(M, float), np.array(C, float)
    b1_, b0_ = np.polyfit(M, C, 1)
    res = C - (b0_ + b1_ * M)
    R['sec22'] = dict(n_blocks=len(M), corr=float(np.corrcoef(M, C)[0, 1]), slope_qh_per_seg=float(b1_), intercept=float(b0_),
                      resid_std_qh=float(res.std()), resid_std_h=float(res.std() / SU), calm_std_qh=float(C.std()),
                      M_mean=float(M.mean()), M_std=float(M.std()), ratio_C_over_12M=float(C.sum() / (12 * M.sum())))
    print('2.2', {k: round(v, 3) for k, v in R['sec22'].items()}, flush=True)
    # ---- 2.3 DJF on eval years
    T2 = np.load(f'{OUT}/b5_targets.npz')['T2']        # (5, 12) quarter-hours
    P3h = {}
    for s in (1, 2, 3):
        Z = np.load(f'{OUT}/b7_eval/P3_s{s}.npz')
        ns = int(Z['nsamp'])
        for k in range(len(Z['v'])):
            P3h.setdefault(k // ns, []).append(Z['v'][k])
    rows = []
    for i, q in enumerate(ev):
        nd = q['ndays']
        H = nd * 24
        mon = (q['t0'] + np.arange(H).astype('timedelta64[h]')).astype('datetime64[M]').astype(np.int64) % 12 + 1
        djf = np.isin(mon, (12, 1, 2))
        _, y, hrs = blocks_of(q)
        blk = np.searchsorted(BSEG * 144, np.arange(H), side='right') - 1
        tgt = (T2[i] / SU / np.maximum(hrs, 1))[blk]
        real = (q['v'][:H] < CALM)
        gen = np.array([(v[:H] < CALM)[djf].mean() for v in P3h[i]])
        rows.append(dict(year=int(str(q['t0'])[:4]), hours=int(djf.sum()), T2=float(tgt[djf].mean()), real=float(real[djf].mean()),
                         P3_mean=float(gen.mean()), P3_min=float(gen.min()), P3_max=float(gen.max()),
                         T2_all=float(tgt.mean()), real_all=float(real.mean())))
    tot = {k: float(np.average([r[k] for r in rows], weights=[r['hours'] for r in rows])) for k in ('T2', 'real', 'P3_mean')}
    R['sec23'] = dict(per_year=rows, pooled=tot, T2_vs_real=tot['T2'] / tot['real'] - 1, P3_vs_real=tot['P3_mean'] / tot['real'] - 1,
                      P3_vs_T2=tot['P3_mean'] / tot['T2'] - 1)
    for r in rows:
        print('2.3', r, flush=True)
    print('2.3 pooled', tot, 'T2/real-1', round(R['sec23']['T2_vs_real'], 4), 'P3/real-1', round(R['sec23']['P3_vs_real'], 4),
          'P3/T2-1', round(R['sec23']['P3_vs_T2'], 4), flush=True)
    json.dump(R, open(f'{OUT}/b9_check.json', 'w'), indent=1, default=float)
    # ---- plot
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 4, figsize=(18, 8))
    for j, nm in enumerate(('skel', 'hour')):
        for i, w in enumerate(('low', 'high')):
            a1, a2 = ax[j, 2 * i], ax[j, 2 * i + 1]
            for src, col in (('real', 'k'), ('P3', 'C1')):
                H = R['hazard'][f'{src}_{nm}'][w]
                h, r = np.array(H['h']), np.array(H['risk'])
                d = np.arange(1, len(h) + 1)
                ok = r >= 10
                a1.plot(d[ok], h[ok], 'o-', ms=3, color=col, label=src)
                a2.loglog(d, np.maximum(H['surv'], 1e-4), '-', color=col, label=src)
            a1.set_title(f'{nm} {w}: hazard h(d) (risk>=10)')
            a1.set_xlabel('d (3 h segments)' if nm == 'skel' else 'd (hours)')
            a2.set_title(f'{nm} {w}: survival (log-log)')
            a1.legend()
            a2.legend()
    fig.tight_layout()
    fig.savefig(f'{OUT}/b9_hazard.png', dpi=90)


if __name__ == '__main__':
    main()
