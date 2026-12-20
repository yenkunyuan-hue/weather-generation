"""B23 generation (inference only): one column, one month-block rule, one sampling seed, one part of the samples; 21 source years in one batch.
COL    F-eL | F | C24s  (+ A_r line of B21, step 1000), S1 (K chain as is: existing A6 + existing DF3)
       T1 | T2          F-eL + A_r with training seed 1 / 2 of F and of the A_r line (b23_train)
       U1 | U2          F-eL + A_r with B15's training seed 1 / 2 of TopM, TopJ and the state layer; solar K and everything below as seed 0
RULE   rtail (R-tail's month-block rule) | rm1 (R-m1's, b18_gen.R18)
SEED   1, 2, 3 (sampling: one seed sets every random number of the chain; the B22 samples, gseed 7, are seed 0)
PART   a = 8 samples per source year, b = 9
python -m b1.b23_gen COL RULE SEED PART    -> b1/out/b23/gen/{COL}_{RULE}_s{SEED}{PART}.npz / .json
python -m b1.b23_gen check COL             block 0 with gseed 7: first attempts and tries against the stored seed-0 file
python -m b1.b23_gen tiny COL RULE         2 years x 2 samples, everything, -> b1/out/b23/smk
"""
import json
import os
import sys
import time

os.environ.setdefault('B16_BD', 'b1/out/b22')

import numpy as np                 # noqa: E402
import torch                       # noqa: E402

import b1.b15r_gen as R            # noqa: E402
import b1.b18_gen as B18           # noqa: E402
import b1.b22_full as F22          # noqa: E402
import b1.b22_lib as U             # noqa: E402
from b1.b15s_gen import BSEG, CALM, H, NBLK, groups   # noqa: E402
from b1.prep import OUT            # noqa: E402

BD = f'{OUT}/b23'
GD = f'{BD}/gen'
YEARS = [y for g in ('hold', 'eval', 'train') for y in groups(g)[0]]          # the order of the seed-0 batch
PARTS = dict(a=8, b=9)
OLD = {'S1': 'b16/gen/FULL_S1', 'F-eL': 'b22/gen/FULL_B22-F-eL-b1000', 'C24s': 'b21/gen/FULL_B21-C24s-AR1000'}


def gseed_of(seed, part):
    return 7 if seed == 0 else 2300000 + 10000 * seed + 1000 * 'ab'.index(part)


def factory(col, rule):
    base = R.Re if rule == 'rtail' else B18.R18
    nm = 'R-tail' if rule == 'rtail' else 'R-m1'
    skel, tex, up = col, 'b1000', 0
    if col[0] == 'T':
        t = int(col[1])
        sp = U.spec
        U.spec = lambda c: tuple(f'{BD}/m/F_t{t}.pt' if k == 4 else x for k, x in enumerate(sp(c)))
        F22.ARD['t'] = (f'{BD}/ar_t{t}', '1000')
        skel, tex = 'F-eL', 't'
    elif col[0] == 'U':
        skel, up = 'F-eL', int(col[1])
    C = base if col == 'S1' else F22.prepare(skel, tex)(base)
    if up:
        from b1.b15s_gen import GEN, ST, load_net
        D = C

        class C(D):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                dev = R.dev
                self.mnet, self.jnet = (load_net(f'{GEN.MDIR}/{k_}_A_s{up}.pt', dev) for k_ in 'MJ')
                nb = self.nb = ST.load_nb(up)
                self.pv, self.pc = nb.pv.to(dev).float(), nb.pc.to(dev).float()
                self.nbmu, self.nbsd = (torch.tensor(np.asarray(x), dtype=torch.float64, device=dev) for x in (nb.mu, nb.sd))
    return lambda ys, ns, gs: C(nm, 0, ys, ns, gs)


def save(K, path, ys, ns, extra):
    N_ = lambda x: x.cpu().numpy()
    A = K.A
    nd = N_(K.ndy[K.yi])
    Z = dict(v=N_(A['v']), ghi=N_(A['ghi']), V144=N_(A['six'][:, :, 0]).astype(np.float32), V24=N_(A['hk24'][:, :, 0]), V3=N_(A['hk3'][:, :, 0]),
             A6=N_(A['A6']), c3=N_(A['c3']).astype(np.int8), mdead_row=N_(K.dead), Cgen=N_(K.Cgen), Csrc=N_(K.Cs),
             years=np.array(ys), nsamp=ns, ndays=nd[::ns], **{f'L_{k}': v for k, v in K.log.items()})
    if hasattr(K, 'Vgen'):
        Z.update(Vgen=N_(K.Vgen), Vsrc=N_(K.Vs))
    low = (Z['v'] < CALM) & (np.arange(H)[None] < 24 * nd[:, None])
    C = np.stack([low[:, BSEG[b] * 144:BSEG[b + 1] * 144].sum(1) for b in range(NBLK)], 1)
    assert np.isfinite(Z['v']).all() and np.array_equal(C, Z['Cgen']), 'calm bookkeeping'
    np.savez(f'{path}.tmp.npz', **Z)
    os.replace(f'{path}.tmp.npz', f'{path}.npz')
    json.dump(dict(solver_fails=K.fails, attempts_batch=K.natt, days_drawn=K.days_drawn, rows_batch=K.N, sec=K.sec, ustat=dict(U.STAT),
                   node=os.uname().nodename, job=os.environ.get('SLURM_JOB_ID'), **extra), open(f'{path}.json', 'w'), indent=1)


def run(col, rule, seed, part, ys=YEARS, ns=None, gd=GD):
    os.makedirs(gd, exist_ok=True)
    path = f'{gd}/{col}_{rule}_s{seed}{part}'
    if os.path.exists(f'{path}.json'):
        print(path, 'already done', flush=True)
        return
    ns, gs, t0 = ns or PARTS[part], gseed_of(seed, part), time.time()
    mk = factory(col, rule)
    torch.manual_seed(gs)
    K = mk(ys, ns, gs).run()
    save(K, path, ys, ns, dict(col=col, rule=rule, seed=seed, part=part, gseed=gs, years=ys, nsamp=ns, sec_total=time.time() - t0))
    print('DONE', path, f'{time.time() - t0:.0f}s', 'attempts', K.natt, 'solver fails', K.fails, 'rule U', U.STAT, flush=True)


class Stop(Exception):
    pass


def check(col):
    mk = factory(col, 'rtail')
    torch.manual_seed(7)
    K = mk(YEARS, 8, 7)
    tol = K.tol

    def tol1(b, r):
        if b:
            raise Stop
        return tol(b, r)
    K.tol = tol1
    try:
        K.run()
    except Stop:
        pass
    Z = [np.load(f'{OUT}/{OLD[col]}_s0_{g}.npz') for g in ('hold', 'eval', 'train')]
    for k in ('first', 'tries'):
        o = np.concatenate([z[f'L_{k}'][:, 0] for z in Z])
        n = K.log[k][:, 0]
        print('CHECK', col, k, 'equal rows', int((o == n).sum()), '/', len(o), 'max diff', float(np.abs(o - n).max()), 'mean', float(o.mean()), float(n.mean()), flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'check':
        check(a[1])
    elif a[0] == 'tiny':
        run(a[1], a[2], 9, 'a', [2019, 2005], 2, f'{BD}/smk')
    else:
        for p in a[3].split(','):
            run(a[0], a[1], int(a[2]), p)
