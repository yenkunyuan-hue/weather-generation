"""B6 section 7: evaluation columns, 2021-2025 x 8 samples, DF3 (DF3-m), eta 0, month targets T2 (b5_targets.npz).
python -m b1.b6_eval TAG COL[+COL...]   columns: C1 C2 C3-cls C3-tilt C4-cls C4-tilt C4b C5 C6
Same generator / DF seeds in every column. Saves hourly samples per column (b1/out/b6_eval/{col}.npz) and
b1/out/b6_eval_{TAG}.json (B5 table + 7.1-7.8)."""
import json
import os
import sys
import time

import numpy as np
import torch

import b1.b6_gen as G6
from b1.b2_df import cond2
from b1.b3_eval import dfnet
from b1.b3core import TState3
from b1.b4_gen import LookMLP
from b1.b4core import BSEG, NBLK, SU, block_scores
from b1.b5_lag1 import corr, pairs
from b1.b6core import PHI_LOW_NAMES, PHI_TOP_NAMES, load_m, load_w, phi_low, phi_low_np, phi_top, phi_top_np
from b1.core import CALM, KINDS, SPL, TState
from b1.df import sample
from b1.evaluate import diversity, last_layer, ratio, runs, series_metrics, structure, summarize
from b1.prep import OUT

dev = os.environ.get('B1_DEV', 'cuda')
NSAMP = int(os.environ.get('B1_NSAMP', 8))
YEARS = tuple(int(y) for y in os.environ.get('B1_YEARS', '2021,2022,2023,2024,2025').split(','))
DFSTEPS = 100
GSEED, DSEED = 7, 13
LV_ALL = ('W5', 'W4', 'W3', 'top')
COLS = {
    'C1': dict(),
    'C2': dict(calm='G0'),
    'C3-cls': dict(w='cls'),
    'C3-tilt': dict(w='tilt'),
    'C4-cls': dict(w='cls', calm='G1cls'),
    'C4-tilt': dict(w='tilt', calm='G1tilt'),
    'C4b': dict(w='tilt', rounds=('r1', 'r2tilt'), calm='G1tilt'),
    'C5': dict(w='tilt', calm='G1tilt', jump=True),
    'C6': dict(ft=True, calm='G2'),
    'P1': dict(w='tilt', calm='G1tilt', tau='auto'),
    'P2': dict(w='tilt', calm='G1tilt', tol=True),
    'P3': dict(w='tilt', calm='G1tilt', tau='auto', tol=True),
}
BLK6 = np.searchsorted(BSEG, np.arange(61), side='right') - 1
POS6 = np.arange(61) - BSEG[BLK6]            # position of each 6-d segment inside its month block (0-based)


class Gen6e(G6.Gen6):
    """+ dead ends per 6-d segment (for 7.5)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.dead_seg = torch.zeros(self.B, self.n6, device=self.dev)

    def choose(self, lvl, lp, logw=None, exc=None, dev_=None):
        before = self.dead_blk[:, self.cur_blk].clone()
        idx = super().choose(lvl, lp, logw, exc, dev_)
        self.dead_seg[:, min(self.cur[0], self.n6 - 1)] += self.dead_blk[:, self.cur_blk] - before
        return idx


def phi_table(lv, rep, sst, W):
    """mean phi per statistic from level arrays lv[K] (B, N) and given s6."""
    P = {k: [] for k in ('top', 3, 4, 5)}
    for n, q in enumerate(rep):
        P['top'].append(phi_top(phi_top_np(lv[24][n].astype(np.float64), lv[144][n].astype(np.float64), q['given'][:, 0].astype(np.float64), sst['sig_d']), W['top'].thr))
        for s in (3, 4, 5):
            kp, ka = SPL[s][1], SPL[s][2]
            P[s].append(phi_low(phi_low_np(lv[kp][n].astype(np.float64), lv[ka][n].astype(np.float64), sst['sig_l'][str(ka)]), W[s].thr))
    return {str(k): np.concatenate(v).mean(0) for k, v in P.items()}


def lag1(daily_list):
    W, C = [], []
    for d, nd in daily_list:
        w, c = pairs(d[:nd], nd)
        W.append(corr(w)), C.append(corr(c))
    return dict(within=float(np.mean(W)), cross=float(np.mean(C)))


def by_position(v, V3, dead_seg, nds):
    """7.5: per position (1..6) in the month block: dead ends, 3 h |diff| max (and mean of per-segment max), longest lull."""
    n = len(v)
    out = {}
    a3 = np.abs(np.diff(V3, axis=1))
    lull = np.zeros((n, 61))
    for k in range(n):
        s, e = runs(v[k][:nds[k] * 24] < CALM)
        seg = np.minimum(s // 144, 60)
        np.maximum.at(lull[k], seg, e - s)
    for p in range(POS6.max() + 1):
        js = np.nonzero(POS6 == p)[0]
        mx = np.stack([a3[:, max(48 * j - 1, 0):48 * j + 47].max(1) for j in js], 1)
        out[str(p + 1)] = dict(n_seg=int(len(js) * n), dead=float(dead_seg[:, js].sum()), d3_max=float(mx.max()), d3_segmax_mean=float(mx.mean()),
                               lull_max=float(lull[:, js].max()), lull_segmax_mean=float(lull[:, js].mean()))
    return out


def persist(vs, nds, p25):
    """(1) share of calm hours in lulls >= 24 / 48 / 72 h, per-year longest lull (mean, max); (2) runs of low-wind days
    (daily mean < train p25): p50 / p90 / p99 / max length, share of runs crossing a 6-d boundary; (3) per month block:
    share of the block's calm hours on its 5 calmest days (blocks with calm > 0)."""
    sh, longest, runs_d, cross, conc = np.zeros(3), [], [], [], []
    tot = 0.
    for v, nd in zip(vs, nds):
        x = v[:nd * 24]
        s, e = runs(x < CALM)
        ln = e - s
        tot += ln.sum()
        for k, L in enumerate((24, 48, 72)):
            sh[k] += ln[ln >= L].sum()
        longest.append(ln.max() if len(ln) else 0)
        dm = x.reshape(-1, 24).mean(1)
        s, e = runs(dm < p25)
        runs_d += (e - s).tolist()
        cross += (s // 6 != (e - 1) // 6).tolist()
        cd = (x < CALM).reshape(-1, 24).sum(1)
        for b in range(NBLK):
            a, z = BSEG[b] * 6, min(BSEG[b + 1] * 6, nd)
            c = np.sort(cd[a:z])[::-1]
            if c.sum() > 0:
                conc.append(c[:5].sum() / c.sum())
    r = np.array(runs_d)
    return dict(lull_share_24_48_72=(sh / max(tot, 1)).tolist(), longest_mean=float(np.mean(longest)), longest_max=float(np.max(longest)),
                lowday_run_p50_p90_p99_max=[float(np.percentile(r, 50)), float(np.percentile(r, 90)), float(np.percentile(r, 99)), float(r.max())],
                lowday_run_cross6=float(np.mean(cross)), n_lowday_runs=int(len(r)), block_top5_share=float(np.mean(conc)))


def main():
    TAG, want = sys.argv[1], sys.argv[2].split('+')
    t0 = time.time()
    D, sst = G6.load_all()
    M = load_m(dev)
    st, ev, tr, a6 = D['st'], D['ev'], D['tr'], D['a6']
    thr = D['sc_formal']
    seqs = [ev[Y] for Y in YEARS]
    rep = [q for q in seqs for _ in range(NSAMP)]
    meta = [((q['t0'] + np.arange(q['H'])).astype('datetime64[M]').astype(np.int64) % 12 + 1, np.arange(q['H']) % 24) for q in seqs]
    tv = tr[0]['v']
    train_seg = np.concatenate([tv[:len(tv) // 144 * 144].reshape(-1, 144), tv[72:72 + (len(tv) - 72) // 144 * 144].reshape(-1, 144)])
    out = f'{OUT}/b6_eval_{TAG}.json'
    RES = json.load(open(out)) if os.path.exists(out) else dict(years=YEARS, nsamp=NSAMP)
    os.makedirs(f'{OUT}/b6_eval', exist_ok=True)
    ts_r = TState3(TState(seqs, st, dev), seqs, dev)
    lv_r = {K: ts_r.hk[K].cpu().numpy() for K in KINDS}
    real_dstd, real_psd = last_layer(np.stack([q['v'] for q in seqs]), lv_r, seqs)
    real3 = np.stack([q['h'][3]['V'] for q in seqs])
    Wref = load_w(G6.WTAG)['cls']
    RES['phi_real_eval'] = {k: v.round(4).tolist() for k, v in phi_table({K: lv_r[K][..., 0] for K in (144, 24, 12, 6, 3)}, seqs, sst, Wref).items()}
    p25 = float(np.quantile(tr[0]['h'][24]['V'], .25))
    RES['persist_real'] = persist([q['v'] for q in seqs], [q['ndays'] for q in seqs], p25)
    RES['p25_train_daily'] = p25
    RES['lag1_real'] = lag1([(q['v'][:q['ndays'] * 24].reshape(-1, 24).mean(1), q['ndays']) for q in seqs])
    Zt = np.load(f'{OUT}/b5_targets.npz')
    zi = [list(Zt['years']).index(Y) for Y in YEARS]
    T2 = torch.tensor(np.repeat(Zt['T2'][zi], NSAMP, 0), dtype=torch.float32, device=dev)
    df, sd, dstep = dfnet('df3m')
    Dl = D['Dl']
    jump = {24: Dl[24], 12: Dl[12], 6: Dl[6], 3: Dl[3]}
    s3r = np.stack([thr.seq_s(q) for q in seqs])
    cal3 = np.stack([np.arange(s3r.shape[1]) < q['ndays'] * 8 for q in seqs])

    def hourly_df(ts, rp):
        H = int(ts.nh.max())
        cs = torch.tensor(np.stack([q['cs'][:H] for q in rp]), dtype=torch.float32, device=dev)
        cond = cond2(ts, a6, cs)
        gen = torch.Generator(device=dev).manual_seed(DSEED)
        vs, gs = [], []
        for a in range(0, len(rp), 8):
            d, dkk = sample(df, cond[a:a + 8], cs[a:a + 8], sd, DFSTEPS, 0.0, gen)
            X = ts.hk[3][a:a + 8, :H // 3]
            V3 = X[..., 0].repeat_interleave(3, 1)
            k3 = torch.where(X[..., 2] > 0, X[..., 1] / X[..., 2].clamp_min(1e-6), torch.zeros_like(X[..., 1])).repeat_interleave(3, 1)
            vs.append((V3 * (1 + d)).cpu().numpy()), gs.append((k3 * (1 + dkk) * cs[a:a + 8]).cpu().numpy())
        return np.concatenate(vs), np.concatenate(gs)

    for name in want:
        cfg = COLS[name]
        t1 = time.time()
        ft = 'ft' if cfg.get('ft') else ''
        top, (nets, steps) = G6.load_top(ft), G6.load_low(ft)
        sel, hist = G6.load_sel_hist(ft)
        wt, wl = G6.weights_of(cfg.get('w'), cfg.get('rounds', ('r1',)))
        qn = G6.load_q6(os.environ.get('B6_QTAG') or cfg['calm']) if 'calm' in cfg else None
        G = Gen6e(top, nets, sel, hist, D['bins6'], a6, st, seqs, NSAMP, dev, GSEED, thr, T2, qn, M, sst,
                  wl=LV_ALL if 'calm' in cfg else (), jump=jump if cfg.get('jump') else None, wtop=wt, wlow=wl)
        if qn is not None:
            G.look = LookMLP(G, qn)
        if 'tau' in cfg or 'tol' in cfg:
            from b1.b6p import choose_tau, eps_units, setup
            tau = 0.
            if cfg.get('tau') == 'auto':
                tau, tres = choose_tau()
                RES['tau_selection'] = dict(chosen=tau, runs=tres)
            eps = eps_units() if cfg.get('tol') else 0
            setup(G, qn, tau=tau, eps=eps, carry=bool(cfg.get('tol')))
            RES.setdefault('p_settings', {})[name] = dict(tau=tau, eps_units=eps, eps_hours=eps / SU)
        G.skeleton()
        tsk = time.time() - t1
        G.a6()
        lv = {K: G.ts.hk[K].cpu().numpy() for K in KINDS}
        v, gg = hourly_df(G.ts, G.rep)
        R = G.report()
        Sb, T = R['Sb'], R['T']
        rows, rr = [], []
        for yi, (q, (mon, hod)) in enumerate(zip(seqs, meta)):
            n = q['ndays'] * 24
            args = (q['cs'][:n], mon[:n], hod[:n], np.array(q['given'])[:, 0], True, 1)
            rows.append([series_metrics(v[yi * NSAMP + j][:n], gg[yi * NSAMP + j][:n], *args) for j in range(NSAMP)])
            rr.append(series_metrics(q['v'][:n], q['ghi'][:n], *args))
        S = summarize(rows, rr)
        S['raw'] = {key: [[float(ratio(x[key], r[key])) for x in xr] for xr, r in zip(rows, rr)] for key in ('mean', 'dstd', 'calm', 'hstd')}
        S['calm_mon_exact'] = None
        S['div'] = diversity({Y: v[yi * NSAMP:(yi + 1) * NSAMP] for yi, Y in enumerate(YEARS)}, {Y: ev[Y] for Y in YEARS}, train_seg)
        ds, ps = last_layer(v, lv, None)
        S['last'] = dict(d_std_ratio=ds / real_dstd, psd3_ratio=ps / real_psd)
        # skeleton checks and tails
        n6 = 61
        days = lv[24][..., 0]
        s6g = days[:, :n6 * 6].reshape(len(days), n6, 6).std(-1)
        s6r = np.stack([q['given'][:n6, 0] for q in G.rep])
        m6g = lv[3][..., 0][:, :n6 * 48].reshape(len(days), n6, 48).mean(-1)
        m6r = np.stack([q['h'][144]['V'][:n6] for q in G.rep])
        S['exact'] = dict(s6_maxerr=float(np.abs(s6g - s6r).max()), m6_maxerr=float(np.abs(m6g - m6r).max()))
        V3 = lv[3][..., 0]
        a3, ar3 = np.abs(np.diff(V3, axis=1)), np.abs(np.diff(real3, axis=1))
        S['tail3'] = dict(gen=[float(np.percentile(a3, 99)), float(np.percentile(a3, 99.9)), float(a3.max())],
                          real=[float(np.percentile(ar3, 99)), float(np.percentile(ar3, 99.9)), float(ar3.max())],
                          exceed=float(np.mean([a3[yi * NSAMP + j].max() > ar3[yi].max() for yi in range(len(YEARS)) for j in range(NSAMP)])))
        dvh = np.abs(np.diff(v, axis=1))
        S['hourly_dv'] = dict(gen_p99=float(np.percentile(dvh, 99)), gen_max=float(dvh.max()),
                              exceed_src_max=float(np.mean([dvh[yi * NSAMP + j].max() > np.abs(np.diff(seqs[yi]['v'])).max()
                                                            for yi in range(len(YEARS)) for j in range(NSAMP)])),
                              real_max=[float(np.abs(np.diff(q['v'])).max()) for q in seqs])
        # 7.1 within-day std (hstd ratio uses whole-year std; within-day: mean daily std)
        wd = np.array([[np.std(v[yi * NSAMP + j][:q['ndays'] * 24].reshape(-1, 24), 1).mean() /
                        np.std(q['v'][:q['ndays'] * 24].reshape(-1, 24), 1).mean() - 1 for j in range(NSAMP)] for yi, q in enumerate(seqs)])
        S['wday'] = dict(mean=float(wd.mean()), in2=float((np.abs(wd) <= .02).mean()), per_year=wd.mean(1).tolist())
        # 7.2
        S['lag1'] = lag1([(v[k][:G.rep[k]['ndays'] * 24].reshape(-1, 24).mean(1), G.rep[k]['ndays']) for k in range(len(v))])
        S['persist'] = persist(list(v), [q['ndays'] for q in G.rep], p25)
        dy = R['dead_blk'].sum(1)
        S['dead_per_year'] = dict(frac_zero=float((dy == 0).mean()), mean=float(dy.mean()), p50=float(np.median(dy)), p90=float(np.percentile(dy, 90)),
                                  max=float(dy.max()), hist={str(int(k)): int((dy == k).sum()) for k in np.unique(dy)})
        bh = np.zeros((len(v), NBLK))
        for k in range(len(v)):
            cg = (v[k] < CALM) & (np.arange(v.shape[1]) < G.rep[k]['ndays'] * 24)
            for b in range(NBLK):
                bh[k, b] = cg[BSEG[b] * 144:BSEG[b + 1] * 144].sum()
        dh = bh - T / SU
        ds_ = (Sb - T) / SU
        S['block_vs_T2'] = dict(calm_h_meanabs=float(np.abs(dh).mean()), calm_h_rms=float(np.sqrt((dh ** 2).mean())), calm_h_maxabs=float(np.abs(dh).max()),
                                score_h_meanabs=float(np.abs(ds_).mean()), score_h_maxabs=float(np.abs(ds_).max()),
                                score_year_h_maxabs=float(np.abs(ds_.sum(1)).max()), per_block_calm_h_bias=dh.mean(0).tolist())
        # 7.4 calm block
        dev_ = Sb - T
        S['block'] = dict(dev_maxabs=float(np.abs(dev_).max()), exact_frac=float((dev_ == 0).mean()), dead=float(R['dead_blk'].sum()),
                          levels={k: dict(dead=v_['dead'], jfail=v_['jfail'], kl=v_['kl_mean']) for k, v_ in R['levels'].items()})
        S['calm_DJF_JJA'] = [S.get('calm_DJF'), S.get('calm_JJA')]
        # 7.5
        S['by_pos'] = by_position(v, V3, G.dead_seg.cpu().numpy(), [q['ndays'] for q in G.rep])
        # 7.8
        S['phi'] = {k: x.round(4).tolist() for k, x in phi_table({K: lv[K][..., 0] for K in (144, 24, 12, 6, 3)}, G.rep, sst, Wref).items()}
        S['weights'] = G6.ess_summary(dict(ess=np.array(G.ess), wlog=R['wlog']))
        S['stats'] = R['stats']
        S['time'] = dict(skeleton=tsk, total=time.time() - t1)
        S['nets_steps'] = steps
        RES[name] = S
        json.dump(RES, open(out, 'w'), indent=1, default=float)
        cr = np.array(S['raw']['calm'])
        np.savez(f'{OUT}/b6_eval/{name}.npz', v=v.astype(np.float32), calm_ratio=cr, years=np.array(YEARS), nsamp=NSAMP,
                 real=np.stack([q['v'] for q in seqs]).astype(np.float32), ndays=np.array([q['ndays'] for q in seqs]),
                 t0=np.array([str(q['t0']) for q in seqs]))
        print(name, f'{time.time() - t1:.0f}s (skel {tsk:.0f}s)', 'calm in2', S['calm']['in2'], 'mean in2', S['mean']['in2'], 'dstd in2', S['dstd']['in2'],
              'damp', [round(S[f'damp_{s}'], 2) for s in ('DJF', 'MAM', 'JJA', 'SON')], 'wday', round(S['wday']['mean'], 4),
              'lag1', S['lag1'], 'acf24', S['acf24'], 'step144', S['step'][144], 'dv max', S['hourly_dv']['gen_max'], 'tail3', S['tail3']['gen'],
              'dead', S['block']['dead'], flush=True)
    print('total', time.time() - t0, flush=True)


if __name__ == '__main__':
    main()
