"""B4 score refinement: unrounded g(m3) and g(m3, season, position in the day) (isotonic per context, train hours);
per year (all years: train, holdout, eval) sum g vs real calm hours H. The version with the smaller max deviation is
kept; score = round(4 g) (unit 1/4 h, 0..12 per 3 h segment). Saves b4_score.pkl and b4_score.json."""
import json
import pickle

import numpy as np

from b1.b4_prep import load
from b1.b4core import SU, Score, block_scores
from b1.core import CALM
from b1.prep import OUT


def main():
    d = load()
    seqs = [(Y, q) for Y, q in zip(d['yr_tr_years'], d['yr_tr'])] + [(2019, d['yr_ho'][0]), (2020, d['yr_ho'][1])] + sorted(d['ev'].items())
    tr = d['tr'][0]
    res = {}
    scs = {}
    for name, ctx_on in (('plain', False), ('ctx', True)):
        sc = Score(tr['v'], tr['t0'], ctx_on)
        scs[name] = sc
        r = dict(nctx=len(sc.tab), min_count=min(sc.ncount))
        for kind in ('g', 's'):
            yr, blk = [], []
            for Y, q in seqs:
                nd = q['ndays']
                V3 = q['h'][3]['V']
                ctx = sc.ctx_np(q['t0'], len(V3))
                x = sc.g_np(V3, ctx) if kind == 'g' else sc.s_np(V3, ctx) / SU
                c3 = (q['v'] < CALM).reshape(-1, 3).sum(1)
                yr.append((Y, float(x[:nd * 8].sum() / c3[:nd * 8].sum())))
                Sb, Hb = block_scores(x[None]), block_scores(c3[None].astype(float))
                blk += list(((Sb - Hb) / np.maximum(Hb, 1))[0])
            dv = np.array([v for _, v in yr]) - 1
            r[kind] = dict(mean_dev=float(dv.mean()), mean_absdev=float(np.abs(dv).mean()), max_absdev=float(np.abs(dv).max()),
                           block_rel_rms=float(np.sqrt(np.mean(np.square(blk)))), years=yr)
        res[name] = r
        print(name, {k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != 'years'}) for k, v in r.items()}, flush=True)
    res['formal'] = min(('plain', 'ctx'), key=lambda n: res[n]['g']['max_absdev'])
    print('formal', res['formal'], 'max dev', res[res['formal']]['g']['max_absdev'], flush=True)
    sc = scs[res['formal']]
    delta, mr = sc.calibrate(d['yr_tr'])
    yr = []
    for Y, q in seqs:
        nd = q['ndays']
        yr.append((Y, float(sc.seq_s(q)[:nd * 8].sum() / (SU * (q['v'][:nd * 24] < CALM).sum()))))
    dv = np.array([v for _, v in yr]) - 1
    tr_dv = np.array([v for Y, v in yr if Y < 2019]) - 1
    res['calibrated'] = dict(delta=delta, train_mean_ratio=mr, all_mean_dev=float(dv.mean()), all_max_absdev=float(np.abs(dv).max()),
                             train_mean_dev=float(tr_dv.mean()), years=yr)
    print('calibrated delta', delta, {k: v for k, v in res['calibrated'].items() if k != 'years'}, flush=True)
    # g(m3, A6) (report only): A6 of the 3 h segment's 6 h parent, 8 quantile bins (train), isotonic in m3 per bin
    a6tr = np.repeat(tr['b3']['A6'], 2)[:len(tr['v']) // 3]
    qe = np.quantile(a6tr, np.linspace(0, 1, 9))[1:-1]
    v = tr['v'][:len(tr['v']) // 3 * 3]
    m = v.reshape(-1, 3).mean(1)
    c = (v.reshape(-1, 3) < CALM).sum(1)
    ab = np.searchsorted(qe, a6tr)
    from b1.b4core import pava_dec
    edges = sc.edges
    nb = len(edges)
    tab = np.zeros((8, nb))
    mi = np.clip(np.searchsorted(edges, m, side='right') - 1, 0, nb - 1)
    for k in range(8):
        sel = ab == k
        cnt = np.bincount(mi[sel], minlength=nb).astype(float)
        sm = np.bincount(mi[sel], weights=c[sel], minlength=nb)
        ne = np.nonzero(cnt > 0)[0]
        g = pava_dec(sm[ne] / cnt[ne], cnt[ne])
        pos = np.searchsorted(ne, np.arange(nb), side='right') - 1
        tab[k] = np.where(pos >= 0, g[np.clip(pos, 0, None)], g[0])
    yr = []
    for Y, q in seqs:
        nd = q['ndays']
        V3 = q['h'][3]['V']
        a6 = np.repeat(q['b3']['A6'], 2)[:len(V3)]
        gg = tab[np.searchsorted(qe, a6), np.clip(np.searchsorted(edges, V3, side='right') - 1, 0, nb - 1)]
        c3 = (q['v'] < CALM).reshape(-1, 3).sum(1)
        yr.append((Y, float(gg[:nd * 8].sum() / c3[:nd * 8].sum())))
    dv = np.array([v for _, v in yr]) - 1
    res['g_m3_A6'] = dict(mean_dev=float(dv.mean()), mean_absdev=float(np.abs(dv).mean()), max_absdev=float(np.abs(dv).max()), years=yr)
    print('g(m3, A6)', {k: v for k, v in res['g_m3_A6'].items() if k != 'years'}, flush=True)
    pickle.dump(sc, open(f'{OUT}/b4_score.pkl', 'wb'))
    json.dump(res, open(f'{OUT}/b4_score.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
