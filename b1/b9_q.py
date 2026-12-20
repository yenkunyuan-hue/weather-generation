"""B9 section 9: the column's calm lookahead q, refit on its own no-calm samples (b9_grun_{COL}_*.npz, as B7 column A),
with one more input: the share of low 3 h segments under the segment (state = 1{3 h mean < CALM} of the sample, which is the
sampled state wherever the mask held). Levels 24 / 12 / 6 (the passes below the top); the top level keeps P3's q where used.
python -m b1.b9_q COL   -> b1/out/b9_q_{COL}.pt, b1/out/b9_q_{COL}.json
"""
import glob
import json
import sys

import numpy as np
import torch

import b1.b4_q as Q4
import b1.b6_gen as G6
from b1.b4core import level_np
from b1.b9_gen import qnet10
from b1.core import CALM
from b1.prep import OUT

KS = (24, 12, 6)


def main(col):
    D, _ = G6.load_all()
    thr = D['sc_formal']
    yrs = D['yr_tr']
    fs = sorted(glob.glob(f'{OUT}/b9_grun_{col}_*.npz'))
    Zs = [np.load(f) for f in fs]
    rows = []
    for Z in Zs:
        for n, yi in enumerate(Z['year_idx']):
            V = {K: Z[f'V{K}'][n] for K in (144, 24, 12, 6, 3)}
            c3 = (V[3] < CALM).astype(float)
            R = {}
            for K in KS:
                X, Y, pos, mon = level_np(V, yrs[yi], K, thr)
                m = K // 3
                lf = c3[:len(X) * m].reshape(len(X), m).mean(1)
                R[K] = (np.concatenate([X, lf[:, None]], 1), Y, pos, mon)
            rows.append(R)
    print(col, 'years', len(rows), flush=True)
    Q4.dev, Q4.NTR = G6.dev, int(round(.9 * len(rows)))
    Q4.QNet = qnet10
    res, nets = {}, {}
    for K in KS:
        net, r = Q4.train_q(K, 'cat', rows)
        nets[K] = net
        res[f'{K}'] = r
    for K in KS:
        c = Q4.calib(rows[Q4.NTR:], nets, K)
        res[f'calib_{K}'] = c
        sig = 0.
        if c['cov90'] < .75:
            grid = (2, 4, 6, 8, 12, 16, 24, 32, 44, 60, 80, 108, 140)
            fits = {s: Q4.calib(rows[:Q4.NTR:6], nets, K, s)['nll'] for s in grid}
            sig = float(min(fits, key=fits.get))
            res[f'calib_{K}_widened'] = Q4.calib(rows[Q4.NTR:], nets, K, sig)
        nets[K].sigma = sig
        res[f'sigma_{K}'] = sig
        print('q9', col, K, res[f'{K}'], c, 'sigma', sig, flush=True)
    torch.save({K: dict(sd=nets[K].state_dict(), kind='cat', sigma=nets[K].sigma) for K in KS}, f'{OUT}/b9_q_{col}.pt')
    json.dump(res, open(f'{OUT}/b9_q_{col}.json', 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1])
