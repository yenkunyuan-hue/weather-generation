"""B9 section 10: one column, one seed, through b6_eval.main (B6-B8 metrics unchanged) + state / mask / retry records.

    python -m b1.b9_eval COL SEED      COL in oracle VS-m VS-t SF-m SF-t;  SEED s -> GSEED = 7 + 1000 s, DSEED = 13 + 1000 s

Every column = P3 (G-tilt, tau = 0.1, eps = 20 + carry, T2) + states + mask (b9_gen) + the column's own q (b9_q_{COL}.pt) below
the top; VS / oracle keep P3's top level (q G1tilt); SF has no calm lookahead on the top level. Dead end -> the synthetic year
is generated again (B8 section 6).
Output: b1/out/b9_eval_{COL}_s{SEED}.json, b1/out/b9_eval/{COL}_s{SEED}.npz
"""
import json
import os
import sys

import numpy as np
import torch

import b1.b6_eval as E
import b1.b6_gen as G6
from b1.b9_gen import COLS, load_feas, load_models, load_q9, low_nets, make_retry_state, state_post
from b1.prep import OUT

P3CFG = dict(w='tilt', calm='G1tilt', tau='auto', tol=True)
LAST = {}


def main():
    col, s = sys.argv[1], int(sys.argv[2])
    assert col in COLS
    E.GSEED, E.DSEED = 7 + 1000 * s, 13 + 1000 * s
    E.COLS[col] = dict(P3CFG)
    from b1.b6p import choose_tau, eps_units
    tau, eps = choose_tau()[0], eps_units()
    qn_top = G6.load_q6(P3CFG['calm']) if COLS[col]['mode'] != 'SF' else None
    qn_low = load_q9(col)
    lnets = low_nets() if COLS[col]['low'] == 't' else None
    post = state_post(col, load_models(), load_feas(), qn_top, qn_low, tau, eps, calm=True, lnets=lnets)
    base = make_retry_state(E.Gen6e, post)

    class Cap(base):
        def skeleton(self, *a, **k):
            if not getattr(self, '_is_sub', False):
                self._post(self)
            r = super().skeleton(*a, **k)
            if not getattr(self, '_is_sub', False):
                LAST['G'] = self
            return r

    E.Gen6e = Cap
    savez = np.savez
    os.makedirs(f'{OUT}/b9_eval', exist_ok=True)

    def savez9(path, *a, **k):
        if '/b6_eval/' in str(path):
            G = LAST['G']
            path = f'{OUT}/b9_eval/{col}_s{s}.npz'
            for K in (144, 24, 12, 6, 3):
                k[f'V{K}'] = G.ts.hk[K][..., 0].cpu().numpy().astype(np.float32)
            for t in (3, 4, 5):
                k[f'Z{t}'], k[f'ZF{t}'] = G.ztok[t].cpu().numpy(), G.zfine[t].cpu().numpy()
            k['dead0'], k['tries'] = G.dead0.cpu().numpy(), G.tries.cpu().numpy()
            k['retry_left'] = G.retry_left
            k['c3'] = G.ts.c3.cpu().numpy().astype(np.int8)
            k['M_b'] = G.M_b
            k['mdead_row'] = G.mdead_row.cpu().numpy()
            k['viol_share'] = G.viol_share()
            k['seed'] = s
        return savez(path, *a, **k)

    np.savez = savez9
    sys.argv = [sys.argv[0], f'__b9_{col}_s{s}', col]
    print('B9 column', col, 'seed', s, 'GSEED', E.GSEED, 'DSEED', E.DSEED, 'tau', tau, 'eps', eps, flush=True)
    E.main()
    src, dst = f'{OUT}/b6_eval___b9_{col}_s{s}.json', f'{OUT}/b9_eval_{col}_s{s}.json'
    R = json.load(open(src))
    G = LAST['G']
    d0 = G.dead0.cpu().numpy()
    lv0 = {k: v['dead'] for k, v in G.wst.items()}
    R[col]['retry'] = dict(dead0_total=float(d0.sum()), years_with_dead0=float((d0 > 0).mean()), tries=G.tries.cpu().numpy().tolist(),
                           tries_total=int(G.tries.sum()), retry_left=G.retry_left, dead_final=float(G.dead_blk.sum()), dead_by_level_all_attempts=lv0)
    R[col]['state'] = G.sreport()
    json.dump(R, open(dst, 'w'), indent=1, default=float)
    os.remove(src)
    print('retry', R[col]['retry'], 'state', R[col]['state'], flush=True)
    print('saved', dst, flush=True)


if __name__ == '__main__':
    main()
