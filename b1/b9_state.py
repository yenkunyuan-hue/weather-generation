"""B9 sections 3-5 (CPU): state models p_V / p_S, month decision M_b, exact block DP sampler.

c_j = 1{3 h mean < CALM}; d_j = length of the current run up to j (cap DCAP = 48).
p(c_j = 1 | c_{j-1}, d_{j-1}, x_j):
  V-inputs x_j: log(day mean / CALM) of the day and of the previous day, position in day (one-hot 8), doy sin/cos, m6, s6
  S-inputs x_j: m6, s6 of the 6-d segment and both neighbours, the 24-d knob (6 values), position in day, doy sin/cos
  model kinds: 'lr'  logistic regression on [spline(continuous), one-hot pos, doy, spline(log d)] fully crossed with c_{j-1}
               'mlp' small MLP (<= 20k params) on [x, c_{j-1}, log d, c_{j-1} log d]
  each also without d ('nod': the log d terms dropped) for the NLL comparison only.
Month decision: M_b ~ round(pred + out-of-fold residual) (ridge / gbr depth 2 by holdout RMSE), clipped to [0, L_b].
DP: backward over (c, d, remaining lows) inside a block, forward sampling; runs carry over block edges.
python -m b1.b9_state   -> b1/out/b9_state.pkl (models), b1/out/b9_state.json (sections 3, 4 acceptance)
"""
import json
import pickle

import numpy as np
import torch
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from b1.b4_diag import blocks_of
from b1.b4core import BSEG, NBLK
from b1.b9_check import hazard
from b1.core import CALM
from b1.evaluate import runs
from b1.prep import OUT

DCAP = 48
B3 = BSEG * 48


# ------------------------------------------------------------------ features
def seg_given(q):
    """per-6-d-segment given arrays (m6, s6, knob raw)."""
    return q['h'][144]['V'], q['given'][:, 0], q['knob']


def x_of(q, kind, dm=None):
    """continuous inputs (n, p) and position (n,) for the 3 h segments of one year. dm: daily means (override, for VS/SF)."""
    nd = q['ndays']
    n = nd * 8
    j = np.arange(n)
    pos = j % 8
    j6 = np.minimum(j // 48, len(q['h'][144]['V']) - 1)
    m6, s6, kn = seg_given(q)
    ang = q['doya'][np.minimum(j * 3 + 1, len(q['doya']) - 1)]
    doy = np.stack([np.sin(ang), np.cos(ang)], 1)
    if kind == 'V':
        if dm is None:
            dm = q['h'][24]['V'][:nd]
        ld = np.log(np.maximum(dm, .1) / CALM)
        day = j // 8
        X = np.stack([ld[day], ld[np.maximum(day - 1, 0)], m6[j6], s6[j6]], 1)
    else:
        n6 = len(m6)
        jm, jp = np.maximum(j6 - 1, 0), np.minimum(j6 + 1, n6 - 1)
        X = np.concatenate([np.stack([m6[j6], s6[j6], m6[jm], s6[jm], m6[jp], s6[jp]], 1), kn[j6]], 1)
    return X, pos, doy


def cd_of(c, c_init=0, d_init=1):
    """previous state (c_{j-1}, d_{j-1}) for each j."""
    n = len(c)
    cp, dp = np.zeros(n, int), np.zeros(n, int)
    pc, pd = c_init, d_init
    for j in range(n):
        cp[j], dp[j] = pc, pd
        pd = min(pd + 1, DCAP) if c[j] == pc else 1
        pc = c[j]
    return cp, dp


class StateModel:
    def __init__(self, kind, model, use_d=True, C=1.0):
        self.kind, self.model, self.use_d, self.C = kind, model, use_d, C

    # design for lr
    def _design(self, X, pos, doy, cp, logd):
        Zc = self.spl.transform(X)
        Fd = self.spl_d.transform(logd[:, None]) if self.use_d else np.zeros((len(X), 0))
        F = np.concatenate([Zc, np.eye(8)[pos], doy, Fd], 1)
        c = cp[:, None].astype(float)
        return np.concatenate([F * (1 - c), F * c, c], 1)

    def _mlp_in(self, X, pos, doy, cp, logd):
        Xs = (X - self.mu) / self.sd
        c = cp[:, None].astype(float)
        ld = logd[:, None] if self.use_d else np.zeros((len(X), 1))
        return np.concatenate([Xs, np.eye(8)[pos], doy, c, ld / 2, c * ld / 2], 1).astype(np.float32)

    def fit(self, X, pos, doy, cp, dp, y, Xv=None, yv=None, seed=0):
        logd = np.log(dp)
        if self.model == 'lr':
            self.spl = SplineTransformer(n_knots=6, degree=3, extrapolation='linear').fit(X)
            self.spl_d = SplineTransformer(n_knots=5, degree=3, extrapolation='linear').fit(np.log(np.arange(1, DCAP + 1))[:, None])
            Z = self._design(X, pos, doy, cp, logd)
            self.sc = StandardScaler().fit(Z)
            self.m = LogisticRegression(C=self.C, max_iter=4000).fit(self.sc.transform(Z), y)
        else:
            self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
            Z = torch.tensor(self._mlp_in(X, pos, doy, cp, logd))
            yt = torch.tensor(y, dtype=torch.float32)
            torch.manual_seed(seed)
            p = Z.shape[1]
            h = 64
            self.net = torch.nn.Sequential(torch.nn.Linear(p, h), torch.nn.SiLU(), torch.nn.Linear(h, h), torch.nn.SiLU(),
                                           torch.nn.Linear(h, 1))
            opt = torch.optim.AdamW(self.net.parameters(), 3e-3, weight_decay=self.C)
            n = len(Z)
            best, bst = 1e9, None
            Zv = None if Xv is None else torch.tensor(self._mlp_in(*Xv))
            for ep in range(60):
                perm = torch.randperm(n)
                for k in range(0, n, 1024):
                    b = perm[k:k + 1024]
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(self.net(Z[b]).squeeze(1), yt[b])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                if Zv is not None:
                    with torch.no_grad():
                        lv = float(torch.nn.functional.binary_cross_entropy_with_logits(self.net(Zv).squeeze(1),
                                                                                        torch.tensor(yv, dtype=torch.float32)))
                    if lv < best:
                        best, bst = lv, {k: v.clone() for k, v in self.net.state_dict().items()}
            if bst is not None:
                self.net.load_state_dict(bst)
            self.nparam = sum(p_.numel() for p_ in self.net.parameters())
        return self

    def p1(self, X, pos, doy, cp, dp):
        logd = np.log(np.asarray(dp, float))
        if self.model == 'lr':
            return self.m.predict_proba(self.sc.transform(self._design(X, pos, doy, cp, logd)))[:, 1]
        with torch.no_grad():
            return torch.sigmoid(self.net(torch.tensor(self._mlp_in(X, pos, doy, cp, logd))).squeeze(1)).numpy().astype(float)

    def table(self, X, pos, doy):
        """P[j, c, d-1] = p(c_j = 1 | c_{j-1} = c, d_{j-1} = d)."""
        n = len(X)
        rep = lambda a: np.repeat(a, 2 * DCAP, 0)
        cc = np.tile(np.repeat([0, 1], DCAP), n)
        dd = np.tile(np.tile(np.arange(1, DCAP + 1), 2), n)
        return self.p1(rep(X), rep(pos), rep(doy), cc, dd).reshape(n, 2, DCAP)


def nll(m, data):
    X, pos, doy, cp, dp, y = data
    p = np.clip(m.p1(X, pos, doy, cp, dp), 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def stack_years(seqs, kind):
    out = [[] for _ in range(6)]
    for q in seqs:
        c = (q['h'][3]['V'][:q['ndays'] * 8] < CALM).astype(int)
        X, pos, doy = x_of(q, kind)
        cp, dp = cd_of(c)
        for a, v in zip(out, (X[1:], pos[1:], doy[1:], cp[1:], dp[1:], c[1:])):
            a.append(v)
    return tuple(np.concatenate(a) for a in out)


# ------------------------------------------------------------------ DP sampler
def block_dp(P, M, c0, d0, rng, nsamp=1):
    """P (L, 2, DCAP): p(c=1 | prev c, prev d). Exact sample of L states with exactly M lows given the state (c0, d0)
    before the block. Returns (nsamp, L) int array, and the final (c, d) per sample."""
    L = len(P)
    M = int(min(max(M, 0), L))
    R = M + 1
    beta = np.zeros((L + 1, 2, DCAP, R))
    beta[L, :, :, 0] = 1.
    didx = np.arange(DCAP)
    dn = np.minimum(didx + 1, DCAP - 1)              # index of d+1 (capped)
    for j in range(L - 1, -1, -1):
        nx = beta[j + 1]
        p1 = P[j][:, :, None]
        # new low: if prev c == 1 -> (1, d+1), else (1, 1); consumes one low (r -> r-1)
        lowc = np.zeros((2, DCAP, R))
        lowc[1, :, 1:] = nx[1, dn, :-1]
        lowc[0, :, 1:] = nx[1, 0, :-1][None]
        highc = np.zeros((2, DCAP, R))
        highc[0] = nx[0, dn]
        highc[1] = nx[0, 0][None]
        b = p1 * lowc + (1 - p1) * highc
        s = b.max()
        beta[j] = b / s if s > 0 else b
    out = np.zeros((nsamp, L), int)
    fin = []
    for k in range(nsamp):
        c, d, r = c0, min(d0, DCAP), M
        for j in range(L):
            p = P[j, c, d - 1]
            nx = beta[j + 1]
            dl = min(d + 1, DCAP) if c == 1 else 1
            dh = min(d + 1, DCAP) if c == 0 else 1
            w1 = p * nx[1, dl - 1, r - 1] if r >= 1 else 0.
            w0 = (1 - p) * nx[0, dh - 1, r]
            new = int(rng.random() * (w0 + w1) < w1) if w0 + w1 > 0 else int(r > 0)
            out[k, j] = new
            if new:
                d, c, r = dl, 1, r - 1
            else:
                d, c = dh, 0
        fin.append((c, d))
    return out, fin


def feasible_M(P, c0, d0, L):
    return 0, L


# ------------------------------------------------------------------ month decision
def block_feats(q, calm_h, kind, dm=None):
    X, _, hrs = blocks_of(q)
    F = [np.concatenate([[calm_h[b] / max(hrs[b], 1)], X[b]]) for b in range(NBLK)]
    F = np.array(F)
    if kind == 'V':
        nd = q['ndays']
        if dm is None:
            dm = q['h'][24]['V'][:nd]
        ex = []
        for b in range(NBLK):
            x = dm[BSEG[b] * 6:min(BSEG[b + 1] * 6, nd)]
            ex.append([(x < CALM).mean(), np.quantile(x, .1), np.quantile(x, .25)])
        F = np.concatenate([F, np.array(ex)], 1)
    return F


def M_of(q):
    c = q['h'][3]['V'][:q['ndays'] * 8] < CALM
    return np.array([c[B3[b]:B3[b + 1]].sum() for b in range(NBLK)], float)


def L_of(q):
    n = q['ndays'] * 8
    return np.array([min(B3[b + 1], n) - B3[b] for b in range(NBLK)], float)


class MModel:
    def __init__(self, kind, reg):
        self.kind, self.reg = kind, reg

    def _r(self):
        if self.reg == 'ridge':
            return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        return GradientBoostingRegressor(max_depth=2, n_estimators=300, learning_rate=0.05, subsample=0.8, random_state=0)

    def fit(self, Xs, ys, Ls):
        """lists per year. target = M / L (fraction); residuals out-of-fold (leave-one-year-out), in segments."""
        X, y, L = np.concatenate(Xs), np.concatenate(ys), np.concatenate(Ls)
        self.r = self._r().fit(X, y / L)
        res = []
        for i in range(len(Xs)):
            idx = [k for k in range(len(Xs)) if k != i]
            r = self._r().fit(np.concatenate([Xs[k] for k in idx]), np.concatenate([ys[k] / Ls[k] for k in idx]))
            res.append(ys[i] - np.clip(r.predict(Xs[i]), 0, 1) * Ls[i])
        self.res = np.concatenate(res)
        return self

    def pred(self, X, L):
        return np.clip(self.r.predict(X), 0, 1) * L

    def draw(self, X, L, rng, n=1):
        mu = self.pred(X, L)
        e = rng.choice(self.res, size=(n, len(mu)))
        return np.clip(np.rint(mu[None] + e), 0, L[None]).astype(int)


def mscore(m, Xs, ys, Ls):
    P = np.concatenate([m.pred(X, L) for X, L in zip(Xs, Ls)])
    Y = np.concatenate(ys)
    e = P - Y
    q = lambda a: np.quantile(m.res, a)
    lo50, hi50, lo90, hi90 = P + q(.25), P + q(.75), P + q(.05), P + q(.95)
    return dict(rmse=float(np.sqrt((e ** 2).mean())), r2=float(1 - (e ** 2).sum() / ((Y - Y.mean()) ** 2).sum()), bias=float(e.mean()),
                cov50=float(((Y >= lo50) & (Y <= hi50)).mean()), cov90=float(((Y >= lo90) & (Y <= hi90)).mean()))


# ------------------------------------------------------------------ statistics of state sequences
def run_long(c, Lmin):
    s, e = runs(c.astype(bool))
    return int(sum(b - a for a, b in zip(s, e) if b - a >= Lmin))


def seq_stats(cs):
    """cs: list of bool arrays per year."""
    lows = []
    for c in cs:
        s, e = runs(c.astype(bool))
        lows += list(e - s)
    lows = np.array(lows)
    return dict(len_q=[float(np.percentile(lows, p)) for p in (50, 90, 99)] + [float(lows.max())],
                L24=float(np.mean([run_long(c, 8) for c in cs])), L48=float(np.mean([run_long(c, 16) for c in cs])),
                L72=float(np.mean([run_long(c, 24) for c in cs])),
                longest_med=float(np.median([max([b - a for a, b in zip(*runs(c.astype(bool)))] + [0]) for c in cs])),
                longest_mean=float(np.mean([max([b - a for a, b in zip(*runs(c.astype(bool)))] + [0]) for c in cs])),
                n_ge16=float(np.mean([sum(1 for a, b in zip(*runs(c.astype(bool))) if b - a >= 16) for c in cs])))


def sample_years(m, seqs, Ms, kind, rng, nsamp=8):
    out = []
    for q, M in zip(seqs, Ms):
        X, pos, doy = x_of(q, kind)
        P = m.table(X, pos, doy)
        n = len(X)
        res = np.zeros((nsamp, n), int)
        st = [(0, 1)] * nsamp
        for b in range(NBLK):
            a, e = B3[b], min(B3[b + 1], n)
            for k in range(nsamp):
                s, fin = block_dp(P[a:e], M[b], st[k][0], st[k][1], rng, 1)
                res[k, a:e] = s[0]
                st[k] = fin[0]
        out += list(res)
    return out


def main(sec):
    from b1.b4_prep import load
    D = load()
    tr, ho, ev = D['yr_tr'], D['yr_ho'], [D['ev'][Y] for Y in sorted(D['ev'])]
    R, models = {'sec3': {}, 'sec4': {}}, {}
    rng = np.random.default_rng(0)
    if sec == 'sec4':
        return main4(D, tr, ho, ev)
    real_c = {nm: [(q['h'][3]['V'][:q['ndays'] * 8] < CALM).astype(int) for q in s] for nm, s in (('tr', tr), ('ho', ho), ('ev', ev))}
    allc = real_c['tr'] + real_c['ho'] + real_c['ev']
    R['sec3']['real21'] = seq_stats(allc)
    R['sec3']['real21']['hazard_low'] = hazard([c.astype(bool) for c in allc], 1, 32)['h']
    for kind in ('V', 'S'):
        dtr, dho, dev_ = stack_years(tr, kind), stack_years(ho, kind), stack_years(ev, kind)
        cands = {}
        for model in ('lr', 'mlp'):
            for C in ((0.1, 1.0) if model == 'lr' else (1e-4,)):
                for use_d in (True, False):
                    m = StateModel(kind, model, use_d, C).fit(*dtr, Xv=dho[:5], yv=dho[5])
                    cands[(model, C, use_d)] = (nll(m, dho), m)
                    print(kind, model, C, 'd' if use_d else 'nod', 'holdout NLL', round(cands[(model, C, use_d)][0], 4), flush=True)
        r = {}
        for use_d in (True, False):
            best = min((k for k in cands if k[2] == use_d), key=lambda k: cands[k][0])
            m = cands[best][1]
            r['d' if use_d else 'nod'] = dict(model=best[0], C=best[1], nll_holdout=nll(m, dho), nll_eval=nll(m, dev_), nll_train=nll(m, dtr),
                                              nparam=getattr(m, 'nparam', None))
            models[(kind, use_d)] = m
        r['base_rate_nll_holdout'] = float(-np.mean(dho[5] * np.log(dtr[5].mean()) + (1 - dho[5]) * np.log(1 - dtr[5].mean())))
        r['cands'] = {f'{k[0]}_{k[1]}_{"d" if k[2] else "nod"}': v[0] for k, v in cands.items()}
        # samples with real x and real M_b: all 21 years x 8
        allq = tr + ho + ev
        for use_d in (True, False):
            S = sample_years(models[(kind, use_d)], allq, [M_of(q) for q in allq], kind, rng, 8)
            st = seq_stats(S)
            st['hazard_low'] = hazard([s.astype(bool) for s in S], 1, 32)['h']
            st['hazard_high'] = hazard([s.astype(bool) for s in S], 0, 32)['h']
            r['samples_' + ('d' if use_d else 'nod')] = st
            print(kind, 'd' if use_d else 'nod', 'samples', {k: v for k, v in st.items() if not k.startswith('hazard')}, flush=True)
        R['sec3'][kind] = r
        print(kind, {k: v for k, v in r.items() if k in ('d', 'nod', 'base_rate_nll_holdout')}, flush=True)
    print('real21', {k: v for k, v in R['sec3']['real21'].items() if k != 'hazard_low'}, flush=True)
    for nm in ('V', 'S'):
        for dd in ('d', 'nod'):
            print('hazard low', nm, dd, np.round(R['sec3'][nm]['samples_' + dd]['hazard_low'][:24], 3).tolist(), flush=True)
    print('hazard low real', np.round(R['sec3']['real21']['hazard_low'][:24], 3).tolist(), flush=True)
    pickle.dump(models, open(f'{OUT}/b9_state3.pkl', 'wb'))
    json.dump(R, open(f'{OUT}/b9_state3.json', 'w'), indent=1, default=float)


def main4(D, tr, ho, ev):
    R, models = {'sec4': {}}, {}
    for kind in ('S', 'V'):
        Xs = {nm: [block_feats(q, blocks_of(q)[1], kind) for q in s] for nm, s in (('tr', tr), ('ho', ho), ('ev', ev))}
        ys = {nm: [M_of(q) for q in s] for nm, s in (('tr', tr), ('ho', ho), ('ev', ev))}
        Ls = {nm: [L_of(q) for q in s] for nm, s in (('tr', tr), ('ho', ho), ('ev', ev))}
        cand = {reg: MModel(kind, reg).fit(Xs['tr'], ys['tr'], Ls['tr']) for reg in ('ridge', 'gbr')}
        sc = {reg: mscore(m, Xs['ho'], ys['ho'], Ls['ho']) for reg, m in cand.items()}
        best = min(sc, key=lambda k: sc[k]['rmse'])
        m = cand[best]
        models[('M', kind)] = m
        # with T2 instead of the real calm hours (what generation uses), eval years
        from b1.b4core import SU
        T2ev = np.load(f'{OUT}/b5_targets.npz')['T2']
        Xt2 = [block_feats(q, np.asarray(t) / SU, kind) for q, t in zip(ev, T2ev)]
        R['sec4'][kind] = dict(chosen=best, holdout_cands=sc, holdout=mscore(m, Xs['ho'], ys['ho'], Ls['ho']),
                               eval=mscore(m, Xs['ev'], ys['ev'], Ls['ev']), eval_T2=mscore(m, Xt2, ys['ev'], Ls['ev']),
                               res_std=float(m.res.std()))
        print('M', kind, best, {k: {a: round(b, 3) for a, b in R['sec4'][kind][k].items()} for k in ('holdout', 'eval', 'eval_T2')}, flush=True)
    pickle.dump(models, open(f'{OUT}/b9_state4.pkl', 'wb'))
    json.dump(R, open(f'{OUT}/b9_state4.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    import sys
    main(sys.argv[1])
