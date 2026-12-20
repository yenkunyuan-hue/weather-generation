"""B1 evaluation: J1 (DF on real 3 h), J2 (AR to 3 h), J3 (AR -> DF eta 0 / eta 1, AR-full). 2021-2025, 8 samples."""
import json
import sys
import time

import numpy as np
import torch

from b1.core import AR, CALM, NB, NS, SPL, KINDS, kfrom
from b1.df import DF, targets
from b1.gen import gen_ar, gen_df, real_state
from b1.prep import OUT, load

import os
dev = os.environ.get('B1_DEV', 'cuda')
NSAMP = int(os.environ.get('B1_NSAMP', 8))
YEARS = tuple(int(y) for y in os.environ.get('B1_YEARS', '2021,2022,2023,2024,2025').split(','))
DFSTEPS = int(os.environ.get('B1_DFSTEPS', 100))
SEAS = {'DJF': (12, 1, 2), 'MAM': (3, 4, 5), 'JJA': (6, 7, 8), 'SON': (9, 10, 11)}
PARTS = sys.argv[1].split(',') if len(sys.argv) > 1 else ['J1', 'J2', 'J3']


def wind_cf(v):
    return np.where(v > 25, 0., np.clip((v ** 3 - 1.5 ** 3) / (12 ** 3 - 1.5 ** 3), 0, 1))


def runs(m):
    m = np.concatenate([[0], m.astype(np.int8), [0]])
    d = np.diff(m)
    s, e = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    return s, e


def q(x, p):
    return [float(np.percentile(x, a)) for a in p] + [float(np.max(x))] if len(x) else [np.nan] * (len(p) + 1)


def series_metrics(v, ghi, cs, months, hod, given6, lulls=True, res=1):
    """one hourly year."""
    n = len(v)
    dm = v.reshape(-1, 24).mean(1)
    kd = kfrom(ghi.reshape(-1, 24).sum(1), cs.reshape(-1, 24).sum(1))
    R = dict(mean=v.mean(), dstd=dm.std(), calm=(v < CALM).mean(), hstd=v.std(), pv=ghi.sum())
    R['calm_mon'] = [float((v[months == m] < CALM).mean()) for m in range(1, 13)]
    mday = months[::24]
    for s, ms in SEAS.items():
        sel = np.isin(months, ms)
        R[f'calm_{s}'] = (v[sel] < CALM).mean()
        prof = np.array([v[sel & (hod == h)].mean() for h in range(24)])
        R[f'damp_{s}'] = prof.max() - prof.min()
    for b in range(4):
        R[f'calm_utc{b}'] = (v[(hod // 6) == b] < CALM).mean()
    x = v - v.mean()
    R['acf24'], R['acf48'] = [float((x[k:] * x[:-k]).sum() / (x * x).sum()) for k in (24, 48)]
    dv = np.diff(v)
    R['adv'] = q(np.abs(dv), (50, 90, 99, 99.9))
    R['rise3'] = q(np.clip(v[3:] - v[:-3], 0, None), (50, 90, 99, 99.9))
    if res == 1:
        t = np.arange(1, n)
        nb = np.abs(dv)[t % 3 != 0].mean()
        R['step'] = {L: float(np.abs(dv)[t % L == 0].mean() / nb) for L in (3, 6, 12, 24, 144)}
    else:                                   # 3 h series: 3 h-only boundaries as the reference
        a3 = np.abs(np.diff(v[::3]))
        t = np.arange(1, len(a3) + 1)
        nb = a3[t % 2 != 0].mean()
        R['step'] = {L: float(a3[t % (L // 3) == 0].mean() / nb) for L in (6, 12, 24, 144)}
    if lulls:
        s, e = runs(v < CALM)
        ln = e - s
        R['lull'] = q(ln, (50, 90, 99))
        tot = ln.sum()
        R['lull12'], R['lull24'] = ln[ln >= 12].sum() / tot, ln[ln >= 24].sum() / tot
        for h in (1, 3, 6):
            ok = e - 1 + h < n
            R[f'post{h}'] = q(v[e[ok] - 1 + h] - v[e[ok] - 1], (50, 90, 99))
    f, P = np.fft.rfftfreq(n, 1.), np.abs(np.fft.rfft(x)) ** 2
    R['psd3'] = P[f > 1 / 3].sum() / P[1:].sum()
    R['cfk'] = float(np.corrcoef(wind_cf(v).reshape(-1, 24).mean(1), kd)[0, 1])
    R['k_clear'], R['k_over'] = (kd > 0.65).mean(), (kd < 0.25).mean()
    R['pvcf_std'] = (ghi.reshape(-1, 24).mean(1) / 1000).std()
    d6 = dm[:len(dm) // 6 * 6].reshape(-1, 6).std(1)
    R['s6'] = d6
    R['s6_given'] = given6[:len(d6)]
    return R


def ratio(g, r):
    return g / r - 1


def summarize(rows, reals):
    """rows: list over years of list over samples of metric dicts; reals: list over years."""
    S = {}
    for key in ('mean', 'dstd', 'calm', 'hstd', 'pv'):
        b = np.array([[ratio(x[key], r[key]) for x in rr] for rr, r in zip(rows, reals)])
        S[key] = dict(mean=float(b.mean()), lo=float(b.min()), hi=float(b.max()), in2=float((np.abs(b) <= .02).mean()),
                      per_year=[float(x) for x in b.mean(1)])
    S['in2_all3'] = float(np.mean([[all(abs(ratio(x[k], r[k])) <= .02 for k in ('mean', 'dstd', 'calm')) for x in rr]
                                   for rr, r in zip(rows, reals)]))
    dm = np.array([[np.array(x['calm_mon']) - np.array(r['calm_mon']) for x in rr] for rr, r in zip(rows, reals)])
    rel = np.array([[np.array(x['calm_mon']) / np.array(r['calm_mon']) - 1 for x in rr] for rr, r in zip(rows, reals)])
    S['calm_mon_pp'] = [float(x) for x in 100 * dm.mean((0, 1))]
    S['calm_mon_rel'] = [float(x) for x in rel.mean((0, 1))]
    S['calm_mon_rms_pp'] = float(100 * np.sqrt((dm ** 2).mean()))
    S['calm_mon_rms_rel'] = float(np.sqrt((rel ** 2).mean()))
    for s in SEAS:
        S[f'calm_{s}'] = float(np.mean([[ratio(x[f'calm_{s}'], r[f'calm_{s}']) for x in rr] for rr, r in zip(rows, reals)]))
        S[f'damp_{s}'] = float(np.mean([[x[f'damp_{s}'] / r[f'damp_{s}'] for x in rr] for rr, r in zip(rows, reals)]))
    for b in range(4):
        S[f'calm_utc{b}_pp'] = float(100 * np.mean([[x[f'calm_utc{b}'] - r[f'calm_utc{b}'] for x in rr] for rr, r in zip(rows, reals)]))
    for k in ('acf24', 'acf48', 'psd3', 'cfk', 'k_clear', 'k_over', 'pvcf_std'):
        S[k] = [float(np.mean([x[k] for rr in rows for x in rr])), float(np.mean([r[k] for r in reals]))]
    for k in ('adv', 'rise3', 'lull', 'post1', 'post3', 'post6'):
        if k in rows[0][0]:
            g = np.array([[x[k] for x in rr] for rr in rows])
            r = np.array([r[k] for r in reals])
            S[k] = dict(gen_mean=[float(x) for x in g.mean((0, 1))], real_mean=[float(x) for x in r.mean(0)],
                        gen_max=float(g[..., -1].max()), real_max=float(r[:, -1].max()),
                        exceed=float((g[..., -1] > r[:, None, -1]).mean()))
    for k in ('lull12', 'lull24'):
        if k in rows[0][0]:
            S[k] = [float(np.mean([x[k] for rr in rows for x in rr])), float(np.mean([r[k] for r in reals]))]
    S['step'] = {L: [float(np.mean([x['step'][L] for rr in rows for x in rr])), float(np.mean([r['step'][L] for r in reals]))]
                 for L in reals[0]['step']}
    g6 = np.concatenate([x['s6'] for rr in rows for x in rr])
    gg = np.concatenate([x['s6_given'] for rr in rows for x in rr])
    S['s6_corr'], S['s6_bias'] = float(np.corrcoef(g6, gg)[0, 1]), float(g6.mean() / gg.mean() - 1)
    return S


def diversity(vs, seqs, train_seg):
    """D1 (pairwise corr of v minus the given 6-d mean, hourly and daily) and D2 (NN distance of 6-d segments)."""
    d1h, d1d, d2 = [], [], []
    for Y, q in seqs.items():
        nd = q['ndays']
        m6 = np.repeat(q['h'][144]['V'], 144)[:nd * 24]
        X = vs[Y][:, :nd * 24] - m6
        Dd = X.reshape(len(X), -1, 24).mean(2)
        for A, out in ((X, d1h), (Dd, d1d)):
            c = np.corrcoef(A)
            out.append(float(c[np.triu_indices(len(A), 1)].mean()))
        seg = vs[Y][:, :360 * 24].reshape(-1, 144)
        d2.append(nn_dist(seg, train_seg))
    d2 = np.concatenate(d2)
    return dict(D1_hourly=float(np.mean(d1h)), D1_daily=float(np.mean(d1d)), D2_p05=float(np.percentile(d2, 5)),
                D2_p50=float(np.percentile(d2, 50)))


def nn_dist(a, b):
    A, B = torch.tensor(a, dtype=torch.float32, device=dev), torch.tensor(b, dtype=torch.float32, device=dev)
    return torch.cat([torch.cdist(A[i:i + 512], B).min(1).values for i in range(0, len(A), 512)]).cpu().numpy() / np.sqrt(144)


def f_from_levels(V, E, Ecs):
    """V, E, Ecs: dict kind -> (B, N). returns per split fw (B, N) and the parent's own dw (B, N), parent start hour."""
    from b1.core import children
    out = {}
    for s, (name, kp, ka, kb, w) in enumerate(SPL):
        if kp not in V or (ka not in V) or (kb not in V):
            continue
        i = np.arange(V[kp].shape[1])
        (ka_, ia), (kb_, ib) = children(s, i)
        if V[ka_].shape[1] <= ia.max() or V[kb_].shape[1] <= ib.max():
            continue
        Vp = V[kp]
        fw = np.where(Vp > 0, w * V[ka_][:, ia] / np.where(Vp > 0, Vp, 1), w)
        out[s] = fw
    return out


def structure(levels, seqs_rep, st):
    """5.4 tables from level arrays: levels kind -> (B, N, 5)."""
    V = {K: levels[K][..., 0] for K in levels}
    E = {K: levels[K][..., 1] for K in levels}
    Ecs = {K: levels[K][..., 2] for K in levels}
    dw = {K: levels[K][..., 3] for K in levels}
    fw = f_from_levels(V, E, Ecs)
    T = {}
    mon = np.array([q['t0'] + np.arange(q['H']) for q in seqs_rep]).astype('datetime64[M]').astype(np.int64) % 12 + 1
    for s, f in fw.items():
        name, kp = SPL[s][0], SPL[s][1]
        st0 = np.array([72 * i + 24 if kp == 48 else 3 * i + 1 if kp == 2 else kp * i for i in range(f.shape[1])])
        m = mon[:, np.minimum(st0, mon.shape[1] - 1)]
        hr = st0 % 24
        tab = {}
        for sn, ms in SEAS.items():
            for h in np.unique(hr):
                sel = np.isin(m, ms) & (hr == h)[None]
                tab[f'{sn}_{h:02d}'] = (float(f[sel].mean()), float(f[sel].std()))
        # fluctuation transfer: tercile of the parent's own |f - w| (from its creation split)
        pd = dw[kp][:, :f.shape[1]] if kp in dw else None
        if pd is not None and kp != 144:
            e = np.quantile(pd, [1 / 3, 2 / 3])
            g = np.digitize(pd, e)
            tab['transfer'] = [float(f[g == j].std()) for j in range(3)]
        T[name] = tab
    return T


def last_layer(v, ts_levels, seqs_rep):
    V3 = ts_levels[3][..., 0]
    H = v.shape[1]
    r = np.repeat(V3, 3, 1)[:, :H]
    d = np.where(r > 0, v / np.where(r > 0, r, 1) - 1, 0)
    x = v - v.mean(1, keepdims=True)
    f, P = np.fft.rfftfreq(H, 1.), np.abs(np.fft.rfft(x, axis=1)) ** 2
    return float(d.std()), float((P[:, f > 1 / 3].sum(1) / P[:, 1:].sum(1)).mean())


def main():
    t0 = time.time()
    D = load()
    st, ev, tr = D['st'], D['ev'], D['tr']
    seqs = [ev[Y] for Y in YEARS]
    ar = AR().to(dev).eval()
    ck = torch.load(f'{OUT}/ar_best.pt', map_location=dev)
    ar.load_state_dict(ck['net'])
    df = DF().to(dev).eval()
    dk = torch.load(f'{OUT}/df_best.pt', map_location=dev)
    df.load_state_dict(dk['net'])
    sd = dk['sd']
    print('AR step', ck['step'], 'DF step', dk['step'], flush=True)
    meta = [(q['doyi'], (q['t0'] + np.arange(q['H'])).astype('datetime64[M]').astype(np.int64) % 12 + 1,
             (np.arange(q['H']) % 24)) for q in seqs]
    reals = []
    for q, (_, mon, hod) in zip(seqs, meta):
        n = q['ndays'] * 24
        reals.append(series_metrics(q['v'][:n], q['ghi'][:n], q['cs'][:n], mon[:n], hod[:n], np.array(q['given'])[:, 0]))
    tv = tr[0]['v']
    train_seg = tv[:len(tv) // 144 * 144].reshape(-1, 144)
    train_seg = np.concatenate([train_seg, tv[72:72 + (len(tv) - 72) // 144 * 144].reshape(-1, 144)])
    real_v = {Y: ev[Y]['v'][None] for Y in YEARS}
    RES = dict(years=YEARS, nsamp=NSAMP, D2_real=dict(p05=float(np.percentile(nn_dist(np.concatenate([ev[Y]['v'][:360 * 24].reshape(-1, 144) for Y in YEARS]), train_seg), 5)),
                            p50=float(np.percentile(nn_dist(np.concatenate([ev[Y]['v'][:360 * 24].reshape(-1, 144) for Y in YEARS]), train_seg), 50))),
               AR_step=ck['step'], DF_step=dk['step'])
    # real d std / psd3 for last-layer ratios
    ts_r, rep_r = real_state(seqs, 1, st, dev)
    lv_r = {K: ts_r.hk[K].cpu().numpy() for K in KINDS}
    vr = np.stack([q['v'] for q in seqs])
    real_dstd, real_psd = last_layer(vr, lv_r, seqs)
    RES['real_last'] = dict(d_std=real_dstd, psd3=real_psd)
    RES['struct_real'] = structure(lv_r, rep_r, st)

    def score(name, v, g, rep, levels=None, real=None, res=1):
        """real: list per year of (v, ghi) reference series (default: the real hourly year)."""
        rows, rr = [], []
        for yi, (q, (_, mon, hod)) in enumerate(zip(seqs, meta)):
            n = q['ndays'] * 24
            rv, rg = real[yi] if real is not None else (q['v'], q['ghi'])
            args = (q['cs'][:n], mon[:n], hod[:n], np.array(q['given'])[:, 0], True, res)
            rows.append([series_metrics(v[yi * NSAMP + j][:n], g[yi * NSAMP + j][:n], *args) for j in range(NSAMP)])
            rr.append(series_metrics(rv[:n], rg[:n], *args))
        S = summarize(rows, rr)
        S['div'] = diversity({Y: v[yi * NSAMP:(yi + 1) * NSAMP] for yi, Y in enumerate(YEARS)}, {Y: ev[Y] for Y in YEARS}, train_seg)
        if levels is not None:
            ds, ps = last_layer(v, levels, rep)
            S['last'] = dict(d_std_ratio=ds / real_dstd, psd3_ratio=ps / real_psd)
        RES[name] = S
        json.dump(RES, open(f'{OUT}/eval{os.environ.get("B1_TAG", "")}.json', 'w'), indent=1, default=float)
        print(name, 'done', f'{time.time() - t0:.0f}s', flush=True)

    if 'J1' in PARTS:
        ts, rep = real_state(seqs, NSAMP, st, dev)
        lv = {K: ts.hk[K].cpu().numpy() for K in KINDS}
        for eta in (0.0, 1.0):
            v, g = gen_df(df, ts, rep, sd, eta, 11, dev, steps=DFSTEPS)
            score(f'J1_eta{int(eta)}', v, g, rep, lv)
    if 'J2' in PARTS or 'J3' in PARTS:
        ts, rep, hist, ent = gen_ar(ar, seqs, st, NSAMP, NS, 7, dev)
        print('AR gen', f'{time.time() - t0:.0f}s', flush=True)
        lv = {K: ts.hk[K].cpu().numpy() for K in KINDS}
        # exactness: generated 6-d means vs given
        V3 = lv[3][..., 0]
        g6 = V3.reshape(len(V3), -1, 48).mean(2)
        RES['exact_6d_maxerr'] = float(np.abs(g6 - lv[144][..., 0][:, :g6.shape[1]]).max())
        p = hist / hist.sum(-1, keepdims=True).clip(1)
        RES['D3_entropy'] = {f'{SPL[s][0]}_{"wk"[j]}': float(-(p[s, j] * np.log(p[s, j] + 1e-12)).sum())
                             for s in range(NS) for j in range(2)}
        RES['D3_pred_entropy'] = {f'{SPL[s][0]}_{"wk"[j]}': float(ent[s, j]) for s in range(NS) for j in range(2)}
        RES['struct_gen'] = structure(lv, rep, st)
        v3 = np.repeat(V3, 3, 1)
        g3 = np.repeat(lv[3][..., 1] / 3, 3, 1)
        real3 = [(np.repeat(q['h'][3]['V'], 3), np.repeat(q['h'][3]['E'] / 3, 3)) for q in seqs]
        score('J2', v3, g3, rep, None, real3, res=3)
        vf, gf = lv[1][..., 0], lv[1][..., 1]
        score('J3_ARfull', vf, gf, rep, lv)
        if 'J3' in PARTS:
            for eta in (0.0, 1.0):
                v, g = gen_df(df, ts, rep, sd, eta, 13, dev, steps=DFSTEPS)
                score(f'J3_eta{int(eta)}', v, g, rep, lv)
    print('total', time.time() - t0)


if __name__ == '__main__':
    main()
