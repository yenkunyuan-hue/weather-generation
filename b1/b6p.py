"""B6 supplement P1 / P2 / P3 (sampling only, nets unchanged; otherwise as C4-tilt).
P1 candidate pruning: in every weighted draw, candidates whose calm-lookahead P < tau x (max P among the candidates) get
   probability 0 (Gen6.prune). tau chosen automatically (python -m b1.b6p TAU, one job per tau): 40 synthetic years with
   train-year given quantities (T2 targets from the leave-one-year-out regression, as for kappa in B5); smallest tau with
   <= 0.5 dead ends per year.
P2 tolerance + carry: block b's P = P(final block score in [T_b - c - eps, T_b - c + eps]), c = sum over the finished blocks
   of (actual - target) (user decision: minus). Blocks finish in order only in the 6 h -> 3 h pass, so c is applied there;
   the 6 d / 1 d / 12 h passes use c = 0 (window around T_b). eps = 1/4 of the T2 holdout RMSE (hours), quarter-hour units.
P3 = P1 + P2."""
import json
import os
import sys
import time

import numpy as np
import torch

import b1.b6_gen as G6
from b1.b4_gen import LookMLP
from b1.b4core import NBLK, SU, lgather
from b1.prep import OUT

dev = os.environ.get('B1_DEV', 'cuda')
TAUS = (0., 1e-4, 1e-3, 1e-2, 3e-2, 0.1)


def eps_units():
    r = json.load(open(f'{OUT}/b5_targets.json'))['holdout']['T2']['rmse_h']
    return int(round(SU * r / 4))


class LookTol(LookMLP):
    """calm lookahead with a target window +-eps around T_b (- carry in the 3 h pass)."""

    def __init__(self, g, qn, eps=0, carry=False):
        super().__init__(g, qn)
        self.eps, self.carry = eps, carry

    def begin(self, kind, blk, T):
        g = self.g
        Teff = T[:, blk].clone()
        if self.carry and kind == 'W5':
            Teff = Teff - (g.cum5 - T[:, :blk].sum(1))
        g.Teff = Teff
        X = T.clone()
        X[:, blk] = (Teff + self.eps).clamp_min(0)          # right-side / truncation length covers the whole window
        super().begin(kind, blk, X)
        self.T = Teff.round().long()

    def cand(self, i, Kc, i0, vals, left0, rightN):
        acc = self.left_cand(Kc, i0, vals, left0, rightN)
        R = G6.window(self.right(i), self.eps)
        S = acc.shape[-1]
        Rg = lgather(R, self.T[:, None] - torch.arange(S, device=self.g.dev)[None] + self.eps)
        return torch.logsumexp(acc + Rg[:, None], -1)


def setup(G, qn, tau=0., eps=0, carry=False):
    G.tau, G.eps = tau, eps
    G.look = LookTol(G, qn, eps, carry)
    return G


def train_T2(D):
    from b1.b4_diag import blocks_of
    from b1.b5_targets import fitpred, largest_remainder
    tr = D['yr_tr']
    out = []
    for i, q in enumerate(tr):
        h = fitpred([p for j, p in enumerate(tr) if j != i], [q])[0][0]
        _, y, _ = blocks_of(q)
        out.append(largest_remainder(int(SU * y.sum()), h))
    return np.stack(out)


def choose_tau():
    res = {}
    for t in TAUS:
        f = f'{OUT}/b6_tau_{t:g}.json'
        if os.path.exists(f):
            res[t] = json.load(open(f))
    ok = [t for t in sorted(res) if res[t]['dead_per_year'] <= .5]
    tau = min(ok) if ok else min(res, key=lambda t: res[t]['dead_per_year'])
    return tau, {f'{t:g}': v for t, v in res.items()}


def main():
    tau = float(sys.argv[1])
    t0 = time.time()
    from b1.b6core import load_m
    D, sst = G6.load_all()
    M = load_m(dev)
    T2 = train_T2(D)
    yrs = D['yr_tr']
    ny = int(os.environ.get('B6_TAUNY', 40))
    idx = [k % len(yrs) for k in range(ny)]
    seqs = [yrs[k] for k in idx]
    T = torch.tensor(T2[idx], dtype=torch.float32, device=dev)
    top, (nets, _) = G6.load_top(), G6.load_low()
    sel, hist = G6.load_sel_hist()
    wt, wl = G6.weights_of('tilt')
    qn = G6.load_q6('G1tilt')
    G = G6.Gen6(top, nets, sel, hist, D['bins6'], D['a6'], D['st'], seqs, 1, dev, 31, D['sc_formal'], T, qn, M, sst,
                wl=('W5', 'W4', 'W3', 'top'), wtop=wt, wlow=wl)
    setup(G, qn, tau=tau)
    G.skeleton()
    R = G.report()
    dead_y = R['dead_blk'].sum(1)
    out = dict(tau=tau, ny=ny, dead=float(dead_y.sum()), dead_per_year=float(dead_y.mean()), frac_years_zero=float((dead_y == 0).mean()),
               kl={k: v['kl_mean'] for k, v in R['levels'].items()}, dead_by_level={k: v['dead'] for k, v in R['levels'].items()},
               block_dev_maxabs=float(np.abs(R['Sb'] - R['T']).max()), sec=time.time() - t0)
    json.dump(out, open(f'{OUT}/b6_tau_{tau:g}.json', 'w'), indent=1)
    print('tau', tau, json.dumps(out), flush=True)


if __name__ == '__main__':
    main()
