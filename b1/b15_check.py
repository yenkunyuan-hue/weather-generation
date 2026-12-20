"""B15 section 6 (CPU): 6.2 data statistics, 6.3 exactness of TopM / log coordinates / block DP.
python -m b1.b15_check stats | exactM | dp"""
import json
import sys

import numpy as np
import torch

from b1.b15core import (BSEG, MI, MTYPES, NBLK, ODIR, block_q, log_shape, mdecode, mtok, mtypes, shape_decode, shape_tokens, slim, solve_log)
from b1.core import CALM
from b1.evaluate import runs


def years():
    from b1.b4_prep import load
    D = load()
    Q = dict(zip(D['yr_tr_years'], D['yr_tr']))
    Q.update({2019: D['yr_ho'][0], 2020: D['yr_ho'][1], **{Y: D['ev'][Y] for Y in range(2021, 2026)}})
    return D, Q


def month_hod(q):
    n = q['ndays'] * 24
    t = q['t0'] + np.arange(n)
    return t.astype('datetime64[M]').astype(np.int64) % 12, np.arange(n) % 24


def climatology(D):
    """month x hour mean wind of the Kasso training years."""
    s, n = np.zeros((12, 24)), np.zeros((12, 24))
    for q in D['yr_tr']:
        m, h = month_hod(q)
        np.add.at(s, (m, h), q['v'][:len(m)]), np.add.at(n, (m, h), 1)
    return s / n


def win_months(q):
    """hour ranges (a, e) of the 12 windows: month and its two neighbours, cut at the year ends."""
    m, _ = month_hod(q)
    st = np.array([np.nonzero(m == k)[0][0] for k in range(12)] + [len(m)])
    return [(st[max(k - 1, 0)], st[min(k + 2, 12)]) for k in range(12)]


def win_max(calm, W):
    s, e = runs(calm)
    return np.array([max(np.max(np.minimum(e, b) - np.maximum(s, a), initial=0), 0) for a, b in W], float)


def dist(x):
    x = np.asarray(x, float)
    return dict(p50=float(np.percentile(x, 50)), p90=float(np.percentile(x, 90)), p99=float(np.percentile(x, 99)), max=float(x.max()),
                ge48=float((x >= 48).mean()), ge72=float((x >= 72).mean()), ge96=float((x >= 96).mean()), n=len(x))


def stats():
    D, Q = years()
    cl = climatology(D)
    an = {Y: q['v'][:q['ndays'] * 24] - cl[month_hod(q)] for Y, q in Q.items()}
    grp = dict(all=list(Q), train=list(range(2005, 2019)), hold=[2019, 2020], eval=list(range(2021, 2026)))
    R = dict(pinned={}, window={}, pairs={})
    for g in ('all', 'train'):
        x = np.concatenate([an[Y] for Y in grp[g]])
        x = x[:len(x) // 24 * 24]
        dm = x.reshape(-1, 24).mean(1)
        R['pinned'][g] = {str(k): dict(hourly=float(np.repeat(dm[:len(dm) // k * k].reshape(-1, k).mean(1), k * 24).var() / x.var()),
                                       daily=float(np.repeat(dm[:len(dm) // k * k].reshape(-1, k).mean(1), k).var() / dm.var())) for k in (1, 3, 6, 12, 24, 30)}
    wm = {Y: win_max(Q[Y]['v'][:Q[Y]['ndays'] * 24] < CALM, win_months(Q[Y])) for Y in Q}
    for g, ys in grp.items():
        R['window'][g] = dist(np.concatenate([wm[Y] for Y in ys]))
        R['window'][g]['year_max'] = [float(wm[Y].max()) for Y in ys]
    c1, c2, ja = [], [], []
    n = 365 * 24
    Ys = sorted(Q)
    for i, A in enumerate(Ys):
        for B in Ys[i + 1:]:
            a, b = an[A][:n], an[B][:n]
            c1.append(np.corrcoef(a.reshape(-1, 24).mean(1), b.reshape(-1, 24).mean(1))[0, 1]), c2.append(np.corrcoef(a, b)[0, 1])
            p, q = Q[A]['v'][:n] < CALM, Q[B]['v'][:n] < CALM
            ja.append((p & q).sum() / (p | q).sum())
    R['pairs'] = {k: dict(mean=float(np.mean(x)), p5=float(np.percentile(x, 5)), p95=float(np.percentile(x, 95))) for k, x in
                  (('daily_anom_corr', c1), ('hourly_anom_corr', c2), ('calm_jaccard', ja))}
    # knob: quantiles of 3 h means instead of hourly values (what DF3 gets in the J / M columns)
    e = []
    for Y in range(2005, 2019):
        v = Q[Y]['v']
        for w0 in range(0, 60, 4):
            x = v[w0 * 144:min(61, w0 + 4) * 144]
            e.append(np.quantile(x.reshape(-1, 3).mean(1), [.1, .25, .5]) - np.quantile(x, [.1, .25, .5]))
    R['knob_q_3h_minus_1h'] = dict(mean=np.mean(e, 0).tolist(), sd=np.std(e, 0).tolist(), knob_sd=D['st'].kn_sd[2:5].tolist())
    json.dump(R, open(f'{ODIR}/check_stats.json', 'w'), indent=1)
    print(json.dumps(R, indent=1), flush=True)


def exactM():
    D, Q = years()
    R = {}
    T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float64)
    sl = [slim(q) for q in D['tr']] + [slim(q) for q in Q.values()]
    for n in (5, 6):
        err = dict(m6=0., s6=0., k6=0., sk6=0., mu=0., sig=0., K=0., sigK=0., mu_bin=0., sig_bin=0., K_bin=0., sigK_bin=0., fail=0, fail_bin=0, N=0)
        rng = np.random.default_rng(0)
        for s in sl:
            a = np.arange(len(s['m6']) - n + 1)
            B = block_q(s, a, n)
            g, gK = rng.choice([-1., 1.], len(a)), rng.choice([-1., 1.], len(a))
            X, ok = mtok(B, g, gK)
            for tag, XX in (('', X), ('_bin', None)):
                if XX is None:                                    # arbitrary tokens inside the ranges seen: the identities must still hold
                    XX = X[rng.permutation(len(X))]
                m, sd, k, sk, f = mdecode(T(XX), n, T(B['mu']), T(B['sig']), T(B['K']), T(B['sigK']), T(B['w']), T(g), T(gK))
                w = T(B['w'])
                err['fail' + tag] += int((f > 0).sum())
                o = f == 0
                mx = lambda x: float(x[o].abs().max()) if o.any() else 0.
                mu, Kb = m.mean(1), (w * k).sum(1)
                err['mu' + tag] = max(err['mu' + tag], mx(mu - T(B['mu'])))
                err['sig' + tag] = max(err['sig' + tag], mx((((m - mu[:, None]) ** 2).mean(1) + (sd ** 2).mean(1)).sqrt() - T(B['sig'])))
                err['K' + tag] = max(err['K' + tag], mx(Kb - T(B['K'])))
                err['sigK' + tag] = max(err['sigK' + tag], mx(((w * (k - Kb[:, None]) ** 2).sum(1) + (w * sk ** 2).sum(1)).sqrt() - T(B['sigK'])))
                if tag == '':
                    for nm, x, y in (('m6', m, B['m']), ('s6', sd, B['sd']), ('k6', k, B['k']), ('sk6', sk, B['sk'])):
                        err[nm] = max(err[nm], mx(x - T(y)))
                    err['N'] += len(a)
                assert (m[o] > 0).all() and (sd >= 0).all()
        R[f'TopM_n{n}'] = err
    # TopJ log coordinate
    e = dict(days=0., mean=0., std=0., fail=0, N=0, b=[], cv=[])
    for s in sl:
        w, b = log_shape(s['days'])
        g = np.ones(len(w))
        tau, sg = shape_tokens(w, g)
        x, f, bb = solve_log(shape_decode(T(tau), T(sg), T(g)), T(s['m6']), T(s['s6']))
        o = ~f
        e['fail'] += int(f.sum())
        e['N'] += len(w)
        e['days'] = max(e['days'], float((x - T(s['days']))[o].abs().max()))
        e['mean'] = max(e['mean'], float((x.mean(1) - T(s['m6']))[o].abs().max()))
        e['std'] = max(e['std'], float((x.std(1, unbiased=False) - T(s['s6']))[o].abs().max()))
        e['b'].append(bb.numpy()), e['cv'].append(s['s6'] / s['m6'])
    b, cv = np.concatenate(e['b']), np.concatenate(e['cv'])
    e['b'], e['cv'] = [float(np.percentile(b, p)) for p in (1, 50, 99, 100)], [float(np.percentile(cv, p)) for p in (1, 50, 99, 100)]
    R['TopJ'] = e
    json.dump(R, open(f'{ODIR}/check_exact_coord.json', 'w'), indent=1)
    print(json.dumps(R, indent=1), flush=True)


def dp(n=3000):
    """6.3: the K model's tables (the DP code is the same for K+nb): sum exact; beta = 1 equals the unconstrained sampler in
    distribution; log P(sum = M) against Monte Carlo; plus the B13 K-g sampler (b10_pv2.draw_stretch2) on the same inputs."""
    from b1.b10_pv2 import draw_stretch2
    from b1.b15_state import B3, draw_block, k_tables, states_free
    from b1.b9_state import seq_stats
    D, Q = years()
    tab = k_tables(None)
    rng = np.random.default_rng(1)
    R = {}
    for Y, b in ((2020, 0), (2020, 6), (2019, 11)):
        q = Q[Y]
        P1, LPC = tab(q, q['h'][24]['V'][:q['ndays']].astype(float))
        a, e = B3[b] // 8, min(B3[b + 1] // 8, q['ndays'])
        p, l = P1[a:e], LPC[a:e]
        F = np.array([states_free(p, l, rng) for _ in range(n)])
        O = np.array([draw_block(p, l, 0, 0, rng, beta_one=True)[0] for _ in range(n)])
        M = int(round(F.sum(1).mean()))
        C = [draw_block(p, l, 0, M, rng) for _ in range(n // 3)]
        S2 = np.array([draw_stretch2(p, l, 0, M, rng)[0] for _ in range(n // 3)])
        X = np.array([c[0] for c in C])
        ml = lambda Z: float(np.mean([max([t - s for s, t in zip(*runs(z.astype(bool)))] + [0]) for z in Z]))
        sel = F[F.sum(1) == M]
        R[f'{Y}_b{b}'] = dict(sum_exact=bool((X.sum(1) == M).all()), M=M, logP=C[0][2], logP_mc=float(np.log(max((F.sum(1) == M).mean(), 1e-9))),
                              free_mean_sum=float(F.sum(1).mean()), beta1_mean_sum=float(O.sum(1).mean()), free_sd=float(F.sum(1).std()), beta1_sd=float(O.sum(1).std()),
                              max_abs_marginal_diff=float(np.abs(F.mean(0) - O.mean(0)).max()), mc_3se=float(3 * np.sqrt(.5 / n)),
                              longest=dict(free=ml(F), beta1=ml(O), dp=ml(X), K_g_dp=ml(S2), free_given_sum=ml(sel) if len(sel) else None),
                              dp_vs_Kg_marginal=float(np.abs(X.mean(0) - S2.mean(0)).max()))
        print(Y, b, R[f'{Y}_b{b}'], flush=True)
    # where do the -g columns lose long lulls? real daily means, states only, training years: free / real M_b / M_b from the K-g model
    from b1.b15_state import calm_blocks, mb_feats, mb_model, states_block
    from b1.b9_state import L_of, M_of, block_feats
    from b1.b9_gen import load_models
    from b1.b4_diag import blocks_of
    from b1.b6p import train_T2
    mm, mb = load_models()[('M', 'V')], mb_model()
    T2 = train_T2(D)
    out = {k: [] for k in ('real', 'free', 'real_M', 'C_b', 'T2')}
    for k, q in enumerate(D['yr_tr']):
        dm = q['h'][24]['V'][:q['ndays']].astype(float)
        P1, LPC = tab(q, dm)
        L = L_of(q)
        out['real'].append((q['h'][3]['V'][:len(dm) * 8] < CALM).astype(int))
        for _ in range(8):
            out['free'].append(states_free(P1, LPC, rng))
            out['real_M'].append(states_block(P1, LPC, M_of(q), rng)[0])
            for nm, mu, res in (('C_b', mb.pred(mb_feats(q, calm_blocks(q), dm), L), mb.res), ('T2', mm.pred(block_feats(q, T2[k] / 4, 'V', dm), L), mm.res)):
                out[nm].append(states_block(P1, LPC, np.clip(np.rint(mu + rng.choice(res, size=NBLK)), 0, L).astype(int), rng)[0])
    R['lull_by_M_source'] = {k: dict(seq_stats(v), share48=float(np.mean([sum(t - s for s, t in zip(*runs(c.astype(bool))) if t - s >= 16) / c.sum() for c in v])))
                             for k, v in out.items()}
    for k, v in R['lull_by_M_source'].items():
        print(k, v, flush=True)
    json.dump(R, open(f'{ODIR}/check_dp.json', 'w'), indent=1)


if __name__ == '__main__':
    globals()[sys.argv[1]]()
