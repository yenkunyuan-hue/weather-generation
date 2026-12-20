"""B9 oracle diagnostic (user decision): real daily means (and everything at 1 d and above, as b7_swap '1d') + the source
year's real states; generated from 1 d -> 12 h down with the mask (exact feasibility as the VS columns: B9_EXACT), G-tilt on
the lower levels, no calm lookahead (the states fix calm), no re-generation (dead end -> least-violating token). DF3 after.
LOW = m (P3 lower nets) or t (section 7 nets with the state input). 2021-2025 x 8, one seed.
python -m b1.b9_oracle LOW   -> b1/out/b9_oracle_{LOW}.json, b1/out/b9_oracle/{LOW}.npz
"""
import json
import os
import sys
import time

import numpy as np
import torch

import b1.b6_gen as G6
from b1.b2_df import cond2
from b1.b3_eval import dfnet
from b1.b7_diag import year_metrics
from b1.b7_swap import DFSTEPS, DSEED, GSEED, NSAMP, YEARS, lower_pass, real_state, skel_lulls, summ
from b1.b9_gen import load_feas, load_models, low_nets, make_state
from b1.df import sample
from b1.prep import OUT

dev = G6.dev


def main():
    low = sys.argv[1]
    t0 = time.time()
    D, sst = G6.load_all()
    M = G6.load_m(dev)
    top, (nets, _) = G6.load_top(), G6.load_low()
    sel, hist = G6.load_sel_hist()
    wt, wl = G6.weights_of('tilt')
    st = json.load(open(f'{OUT}/b7_site_stats.json'))
    seqs = [D['ev'][Y] for Y in YEARS]
    T0 = torch.zeros(len(seqs) * NSAMP, 12)
    G = make_state(G6.Gen6)(top, nets, sel, hist, D['bins6'], D['a6'], D['st'], seqs, NSAMP, dev, GSEED, D['sc_formal'], T0, None, M, sst,
                            wl=(), wtop=wt, wlow=wl)
    if low == 't':
        G.nets = dict(G.nets)
        G.nets.update(low_nets())
    G.ts = real_state(G, 24)
    G.set_state('oracle', load_models(), load_feas(), low, None, GSEED)
    G.real_states()
    lower_pass(G, 3)
    G.a6()
    tsk = time.time() - t0
    ts, rp = G.ts, G.rep
    H = int(ts.nh.max())
    cs = torch.tensor(np.stack([q['cs'][:H] for q in rp]), dtype=torch.float32, device=dev)
    df, sd, _ = dfnet('df3m')
    cond = cond2(ts, D['a6'], cs)
    gen = torch.Generator(device=dev).manual_seed(DSEED)
    vs = []
    for a in range(0, len(rp), 8):
        d, _ = sample(df, cond[a:a + 8], cs[a:a + 8], sd, DFSTEPS, 0.0, gen)
        V3 = ts.hk[3][a:a + 8, :H // 3, 0].repeat_interleave(3, 1)
        vs.append((V3 * (1 + d)).cpu().numpy())
    v = np.concatenate(vs)
    V3 = ts.hk[3][..., 0].cpu().numpy()
    nds = [q['ndays'] for q in rp]
    gm = [year_metrics(v[k], nds[k], st['q20'], V3[k]) for k in range(len(v))]
    gs = [skel_lulls(V3[k], nds[k]) for k in range(len(v))]
    rm = [year_metrics(q['v'], q['ndays'], st['q20'], q['h'][3]['V']) for q in seqs]
    rs = [skel_lulls(q['h'][3]['V'], q['ndays']) for q in seqs]
    R = dict(low=low, exact=os.environ.get('B9_EXACT'), gen_hourly=summ(gm), real_hourly=summ(rm), gen_skel3h=summ(gs), real_skel3h=summ(rs),
             state=G.sreport(), sec=dict(skeleton=tsk, total=time.time() - t0))
    os.makedirs(f'{OUT}/b9_oracle', exist_ok=True)
    np.savez(f'{OUT}/b9_oracle/{low}.npz', v=v.astype(np.float32), V3=V3.astype(np.float32), years=np.array(YEARS), nsamp=NSAMP,
             ndays=np.array(nds[::NSAMP]), c3=G.ts.c3.cpu().numpy().astype(np.int8), mdead_row=G.mdead_row.cpu().numpy(), viol_share=G.viol_share())
    json.dump(R, open(f'{OUT}/b9_oracle_{low}.json', 'w'), indent=1, default=float)
    print('oracle', low, f'{time.time() - t0:.0f}s', 'dead/year', R['state']['dead_per_year'], 'viol', R['state']['viol_state_share'], flush=True)
    for k in ('lull_max', 'n_lull48', 'calm_in24', 'calm_in48', 'calm_in72', 'lowday_run_max'):
        print(f'  hourly {k:15s} gen med {R["gen_hourly"][k]["median"]:.3f} mean {R["gen_hourly"][k]["mean"]:.3f} | real med {R["real_hourly"][k]["median"]:.3f}')
    for k in gs[0]:
        print(f'  skel3h {k:15s} gen med {R["gen_skel3h"][k]["median"]:.3f} mean {R["gen_skel3h"][k]["mean"]:.3f} | real med {R["real_skel3h"][k]["median"]:.3f}')


if __name__ == '__main__':
    main()
