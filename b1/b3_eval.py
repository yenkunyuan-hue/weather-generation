"""B3 evaluation. argv[1] = J1 | B3 | B3c | B3L.
J1 : real 3 h skeleton -> DF3c (+ real A6, real calm hours) ; AR-last (B3 lower net).
B3 : B3 skeleton -> A6 -> DF3 (DF3-m) ; -> AR-last.
B3c: B3-c skeleton -> A6 -> DF3c (generated calm hours) ; -> AR-last.
B3L: B3 with real values down to 1 d / 12 h / 6 h, model below -> A6 -> DF3."""
import json
import os
import sys
import time

import numpy as np
import torch

from b1.b2_df import cond2
from b1.b2_df3 import DF3m
from b1.b3_df import DF3c, cond3
from b1.b3_gen import Gen3
from b1.b3_prep import load
from b1.b3core import AR3, TState3, TopNet
from b1.core import CALM, KINDS, TState
from b1.df import sample
from b1.evaluate import SEAS, diversity, last_layer, series_metrics, structure, summarize
from b1.prep import OUT

dev = os.environ.get('B1_DEV', 'cuda')
NSAMP = int(os.environ.get('B1_NSAMP', 8))
YEARS = tuple(int(y) for y in os.environ.get('B1_YEARS', '2021,2022,2023,2024,2025').split(','))
DFSTEPS = int(os.environ.get('B1_DFSTEPS', 100))
WHAT = sys.argv[1]
TAG = os.environ.get('B1_TAG', '')


def nets(var):
    top, low = TopNet().to(dev).eval(), AR3().to(dev).eval()
    ct, cl = (torch.load(f'{OUT}/{var}_{n}_best.pt', map_location=dev) for n in ('top', 'low'))
    top.load_state_dict(ct['net']), low.load_state_dict(cl['net'])
    return top, low, dict(top_step=ct['step'], low_step=cl['step'])


def dfnet(name):
    dk = torch.load(f'{OUT}/{name}_best.pt', map_location=dev)
    df = (DF3c() if name == 'df3c' else DF3m()).to(dev).eval()
    df.load_state_dict(dk['net'])
    return df, dk['sd'], dk['step']


def main():
    t0 = time.time()
    D = load()
    st, ev, tr, bins, a6 = D['st'], D['ev'], D['tr'], D['bins3'], D['a6']
    seqs = [ev[Y] for Y in YEARS]
    meta = [((q['t0'] + np.arange(q['H'])).astype('datetime64[M]').astype(np.int64) % 12 + 1, np.arange(q['H']) % 24) for q in seqs]
    tv = tr[0]['v']
    train_seg = np.concatenate([tv[:len(tv) // 144 * 144].reshape(-1, 144), tv[72:72 + (len(tv) - 72) // 144 * 144].reshape(-1, 144)])
    RES = dict(years=YEARS, nsamp=NSAMP, dfsteps=DFSTEPS)
    out = f'{OUT}/eval_b3{WHAT}{TAG}.json'
    ts_r = TState3(TState(seqs, st, dev), seqs, dev)
    lv_r = {K: ts_r.hk[K].cpu().numpy() for K in KINDS}
    real_dstd, real_psd = last_layer(np.stack([q['v'] for q in seqs]), lv_r, seqs)
    real3 = np.stack([q['h'][3]['V'] for q in seqs])

    def hourly_df(ts, rep, df, sd, calm, seed):
        H = int(ts.nh.max())
        cs = torch.tensor(np.stack([q['cs'][:H] for q in rep]), dtype=torch.float32, device=dev)
        cond = cond3(ts, a6, cs, ts.cn[3]) if calm else cond2(ts, a6, cs)
        gen = torch.Generator(device=dev).manual_seed(seed)
        vs, gs = [], []
        for a in range(0, len(rep), 8):
            d, dkk = sample(df, cond[a:a + 8], cs[a:a + 8], sd, DFSTEPS, 0.0, gen)
            X = ts.hk[3][a:a + 8, :H // 3]
            V3 = X[..., 0].repeat_interleave(3, 1)
            k3 = torch.where(X[..., 2] > 0, X[..., 1] / X[..., 2].clamp_min(1e-6), torch.zeros_like(X[..., 1])).repeat_interleave(3, 1)
            vs.append((V3 * (1 + d)).cpu().numpy()), gs.append((k3 * (1 + dkk) * cs[a:a + 8]).cpu().numpy())
        return np.concatenate(vs), np.concatenate(gs)

    def hourly_ar(ts, rep):
        H = int(ts.nh.max())
        cs = np.stack([q['cs'][:H] for q in rep])
        X = ts.hk[3][:, :H // 3].cpu().numpy()
        k3 = np.repeat(np.where(X[..., 2] > 0, X[..., 1] / np.maximum(X[..., 2], 1e-6), 0.), 3, 1)
        return ts.hk[1][:, :H, 0].cpu().numpy(), k3 * cs

    def score(name, v, g, levels, extra=None):
        rows, rr = [], []
        for yi, (q, (mon, hod)) in enumerate(zip(seqs, meta)):
            n = q['ndays'] * 24
            args = (q['cs'][:n], mon[:n], hod[:n], np.array(q['given'])[:, 0], True, 1)
            rows.append([series_metrics(v[yi * NSAMP + j][:n], g[yi * NSAMP + j][:n], *args) for j in range(NSAMP)])
            rr.append(series_metrics(q['v'][:n], q['ghi'][:n], *args))
        S = summarize(rows, rr)
        S['div'] = diversity({Y: v[yi * NSAMP:(yi + 1) * NSAMP] for yi, Y in enumerate(YEARS)}, {Y: ev[Y] for Y in YEARS}, train_seg)
        ds, ps = last_layer(v, levels, None)
        S['last'] = dict(d_std_ratio=ds / real_dstd, psd3_ratio=ps / real_psd)
        S['hourly_neg'] = float((v < 0).mean())
        if extra:
            S.update(extra)
        RES[name] = S
        json.dump(RES, open(out, 'w'), indent=1, default=float)
        print(name, 'done', f'{time.time() - t0:.0f}s', 'calm in2', S['calm']['in2'], 'step', S['step'], 'last', S['last'], flush=True)

    def skel_extra(g):
        ts = g.ts
        lv = {K: ts.hk[K].cpu().numpy() for K in KINDS}
        days = lv[24][..., 0]
        n6 = days.shape[1] // 6
        s6g = days[:, :n6 * 6].reshape(len(days), n6, 6).std(-1)
        s6r = np.stack([q['given'][:n6, 0] for q in g.rep])
        m6g = lv[3][..., 0][:, :n6 * 48].reshape(len(days), n6, 48).mean(-1)
        m6r = np.stack([q['h'][144]['V'][:n6] for q in g.rep])
        ex = dict(exact_s6_maxerr=float(np.abs(s6g - s6r).max()), exact_m6_maxerr=float(np.abs(m6g - m6r).max()))
        V3 = lv[3][..., 0]
        a3 = np.abs(np.diff(V3, axis=1))
        ar3 = np.abs(np.diff(real3, axis=1))
        ex['tail3'] = dict(gen=[float(np.percentile(a3, 99)), float(np.percentile(a3, 99.9)), float(a3.max())],
                           real=[float(np.percentile(ar3, 99)), float(np.percentile(ar3, 99.9)), float(ar3.max())],
                           exceed=float(np.mean([a3[yi * NSAMP + j].max() > ar3[yi].max() for yi in range(len(YEARS)) for j in range(NSAMP)])))
        ex['neg'] = dict(g.stats)
        ex['pred_entropy'] = {t: a[0] / a[1] for t, a in g.ent.items()}
        ex['struct'] = structure(lv, g.rep, st)
        return ex, lv

    def calm_follow(g, v):
        ts = g.ts
        H = v.shape[1]
        act = (v < CALM)
        Ntot = ts.Ntot.cpu().numpy()
        ratio = act.sum(1) / Ntot
        tok_day = ts.cn[24][:, :H // 24].cpu().numpy()
        act_day = act.reshape(len(v), -1, 24).sum(2)
        tok3 = ts.cn[3][:, :H // 3].cpu().numpy()
        act3 = act.reshape(len(v), -1, 3).sum(2)
        cors, shares = [], []
        for n in range(len(v)):
            nd = g.rep[n]['ndays']
            a, b = tok_day[n, :nd], act_day[n, :nd]
            if a.std() > 0 and b.std() > 0:
                cors.append(np.corrcoef(a, b)[0, 1])
        for yi, q in enumerate(seqs):
            nd = q['ndays'] * 24
            mon = meta[yi][0][:nd]
            X = act[yi * NSAMP:(yi + 1) * NSAMP, :nd]
            sh = np.stack([X[:, np.isin(mon, ms)].sum(1) / X.sum(1) for ms in SEAS.values()], 1)
            real_sh = [float((q['v'][:nd][np.isin(mon, ms)] < CALM).sum() / (q['v'][:nd] < CALM).sum()) for ms in SEAS.values()]
            shares.append(dict(std=sh.std(0).tolist(), mean=sh.mean(0).tolist(), real=real_sh))
        return dict(ratio_mean=float(ratio.mean()), ratio_maxdev=float(np.abs(ratio - 1).max()),
                    day_corr=float(np.mean(cors)), h3_absdiff=float(np.abs(tok3 - act3).mean()),
                    h3_token_calm_share=float(tok3.sum() / (3 * tok3.size)),
                    season_share_std=float(np.mean([np.mean(s['std']) for s in shares])), season=shares)

    if WHAT == 'J1':
        rep = [q for q in seqs for _ in range(NSAMP)]
        df, sd, stp = dfnet('df3c')
        RES['DF3c_step'] = stp
        ts = TState3(TState(rep, st, dev), rep, dev)
        lv = {K: ts.hk[K].cpu().numpy() for K in KINDS}
        v, gg = hourly_df(ts, rep, df, sd, True, 11)
        score('J1_DF3c', v, gg, lv)
        top, low, steps = nets('B3')
        RES['B3_steps'] = steps
        G = Gen3(top, low, bins, a6, st, seqs, NSAMP, 'B3', dev, 7, real_from=3)
        G.arlast()
        v, gg = hourly_ar(G.ts, G.rep)
        score('J1_ARlast', v, gg, lv, dict(neg=dict(G.stats), pred_entropy={t: a[0] / a[1] for t, a in G.ent.items()}))
        return

    var = 'B3c' if WHAT == 'B3c' else 'B3'
    top, low, steps = nets(var)
    RES['steps'] = steps
    if WHAT == 'B3L':
        df, sd, stp = dfnet('df3m')
        for K, nm, s0 in ((24, '1d', 3), (12, '12h', 4), (6, '6h', 5)):
            G = Gen3(top, low, bins, a6, st, seqs, NSAMP, var, dev, 7, real_from=K)
            G.skeleton(s0)
            G.a6()
            ex, lv = skel_extra(G)
            v, gg = hourly_df(G.ts, G.rep, df, sd, False, 13)
            score(f'B3_real{nm}_DF3', v, gg, lv, ex)
        return
    G = Gen3(top, low, bins, a6, st, seqs, NSAMP, var, dev, 7)
    G.skeleton()
    print('skeleton', f'{time.time() - t0:.0f}s', G.stats, flush=True)
    dfn = 'df3c' if var == 'B3c' else 'df3m'
    df, sd, stp = dfnet(dfn)
    RES['DF_step'] = stp
    g = G.fork()
    g.a6()
    ex, lv = skel_extra(g)
    v, gg = hourly_df(g.ts, g.rep, df, sd, var == 'B3c', 13)
    if var == 'B3c':
        ex['calm_follow'] = calm_follow(g, v)
    score(f'{var}_{"DF3c" if var == "B3c" else "DF3"}', v, gg, lv, ex)
    g = G.fork()
    g.arlast()
    ex, lv = skel_extra(g)
    v, gg = hourly_ar(g.ts, g.rep)
    if var == 'B3c':
        ex['calm_follow'] = calm_follow(g, v)
    score(f'{var}_ARlast', v, gg, lv, ex)
    RES['struct_real'] = structure(lv_r, seqs, st)
    json.dump(RES, open(out, 'w'), indent=1, default=float)
    print('total', time.time() - t0)


if __name__ == '__main__':
    main()
