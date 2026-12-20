"""p_V2 (user decision 2026-12-13): state model 'first how many low 3 h segments per day, then where'.

1. count model  P(n_L | m_d, m_{d-1}, m_{d+1}, c_last of the previous day, doy, m6, s6), 9 classes; counts infeasible under
                F(m_d) (B10 section 1, v_min = 0) get probability 0 (masked softmax, also in training).
                Candidates: multinomial logistic regression on spline features ('lin') and a small MLP ('mlp'), weight decay
                grid, chosen by holdout NLL (2019-20). Compared with the n_L distribution implied by p_V (chain over the
                8 segments of the day, real previous state) on the same days.
2. block budget joint DP over the days of a stretch with state (lows used, c_last):
                T_d[c_prev, n, c_last] = P(n | c_prev, x_d) * P(c_last | n, c_prev)  (the second from the p_V chain inside the day
                with exactly n lows) -> exact draw of per-day counts summing to M (nearest feasible M if M has probability 0).
3. arrangement  given (c_prev, n, c_last): the p_V chain of the day conditioned on exactly n lows and the drawn last state.
4. check        real daily means + real M_b, 21 years x 8 draws: skeleton run lengths, L24 / L48 / L72, m_d bin table,
                vs real and vs p_V (B9 block DP, same inputs).
python -m b1.b10_pv2 fit     -> b1/out/b10_pv2.pt, b1/out/b10_pv2.json
python -m b1.b10_pv2 check   -> b1/out/b10_pv2_check.json
"""
import json
import math
import sys

import numpy as np
import torch
from sklearn.preprocessing import SplineTransformer

from b1.b10_gen import feas_k
from b1.b10core import site10
from b1.b4core import NBLK
from b1.b9_state import B3, block_dp, seq_stats, x_of
from b1.core import CALM
from b1.prep import OUT

NC = 9


# ------------------------------------------------------------------ features / data
def day_feats(q, dm, cprev):
    """(nd, 8) continuous day features. dm: daily means (nd,), cprev: state of the previous day's last segment (nd,)."""
    nd = len(dm)
    ld = np.log(np.maximum(dm, .1) / CALM)
    lp = np.concatenate([ld[:1], ld[:-1]])
    ln = np.concatenate([ld[1:], ld[-1:]])
    j6 = np.minimum(np.arange(nd) // 6, len(q['h'][144]['V']) - 1)
    ang = q['doya'][np.minimum(np.arange(nd) * 24 + 12, len(q['doya']) - 1)]
    return np.stack([ld, lp, ln, cprev.astype(float), np.sin(ang), np.cos(ang), q['h'][144]['V'][j6], q['given'][j6, 0]], 1)


def real_days(q):
    nd = q['ndays']
    V = q['h'][3]['V'][:nd * 8].reshape(nd, 8)
    c = (V < CALM).astype(int)
    dm = V.mean(1)
    cprev = np.concatenate([[0], c[:-1, 7]])
    return day_feats(q, dm, cprev), c.sum(1), dm, c


def stack(seqs):
    X, y, m = [], [], []
    for q in seqs:
        a, b, dm, _ = real_days(q)
        X.append(a), y.append(b), m.append(dm)
    return np.concatenate(X), np.concatenate(y), np.concatenate(m)


class CountModel:
    def __init__(self, kind, wd):
        self.kind, self.wd = kind, wd

    def _z(self, X):
        Xs = (X - self.mu) / self.sd
        if self.kind == 'lin':
            S = self.spl.transform(X[:, [0, 1, 2, 6, 7]])
            return torch.tensor(np.concatenate([S, Xs[:, 3:6]], 1), dtype=torch.float32)
        return torch.tensor(Xs, dtype=torch.float32)

    def _mask(self, dm):
        return torch.tensor(feas_k(dm, self.DM))

    def logits(self, X, dm):
        with torch.no_grad():
            z = self.net(self._z(X))
        return z.masked_fill(~self._mask(dm), -1e9)

    def logp(self, X, dm):
        return torch.log_softmax(self.logits(X, dm), 1).numpy().astype(float)

    def fit(self, X, y, dm, Xv, yv, dmv, seed=0):
        self.DM = site10()['DM']
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        if self.kind == 'lin':
            self.spl = SplineTransformer(n_knots=6, degree=3, extrapolation='linear').fit(X[:, [0, 1, 2, 6, 7]])
        Z, Zv = self._z(X), self._z(Xv)
        M, Mv = self._mask(dm), self._mask(dmv)
        yt, yvt = torch.tensor(y), torch.tensor(yv)
        torch.manual_seed(seed)
        p = Z.shape[1]
        self.net = (torch.nn.Linear(p, NC) if self.kind == 'lin' else
                    torch.nn.Sequential(torch.nn.Linear(p, 64), torch.nn.SiLU(), torch.nn.Linear(64, 64), torch.nn.SiLU(), torch.nn.Linear(64, NC)))
        opt = torch.optim.AdamW(self.net.parameters(), 3e-3, weight_decay=self.wd)
        best, bst = 1e9, None
        n = len(Z)
        for ep in range(150):
            perm = torch.randperm(n)
            for k in range(0, n, 512):
                b = perm[k:k + 512]
                loss = torch.nn.functional.cross_entropy(self.net(Z[b]).masked_fill(~M[b], -1e9), yt[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                lv = float(torch.nn.functional.cross_entropy(self.net(Zv).masked_fill(~Mv, -1e9), yvt))
            if lv < best:
                best, bst, self.ep = lv, {k: v.clone() for k, v in self.net.state_dict().items()}, ep
        self.net.load_state_dict(bst)
        self.nparam = sum(q.numel() for q in self.net.parameters())
        return self

    def nll(self, X, y, dm):
        lp = self.logp(X, dm)
        return float(-lp[np.arange(len(y)), y].mean())


# ------------------------------------------------------------------ p_V chain inside a day
def chain_counts(p1, c0):
    """p1 (8, 2): p(c_j = 1 | c_{j-1}). A[n, c_last] = P(exactly n lows and last state c_last | c0)."""
    a = np.zeros((NC, 2))
    a[0, c0] = 1.
    for j in range(8):
        na = np.zeros_like(a)
        for c in (0, 1):
            na[1:, 1] += a[:-1, c] * p1[j, c]
            na[:, 0] += a[:, c] * (1 - p1[j, c])
        a = na
    return a


def day_T(p1, lpc):
    """T[c_prev, n, c_last] = P(n | c_prev) P(c_last | n, c_prev). lpc (2, 9) log count probabilities given c_prev."""
    T = np.zeros((2, NC, 2))
    for c0 in (0, 1):
        A = chain_counts(p1, c0)
        s = A.sum(1, keepdims=True)
        cond = np.where(s > 0, A / np.maximum(s, 1e-300), 0.)
        T[c0] = np.exp(lpc[c0])[:, None] * cond
    return T


def draw_arr(p1, c0, n, cl, rng):
    """one day of 8 states with exactly n lows and last state cl, from the p_V chain."""
    # backward: b[j][r][c] = P(rest feasible | state c at j, r lows left after j)
    b = np.zeros((9, NC, 2))
    b[8, 0, cl] = 1.
    for j in range(7, -1, -1):
        for c in (0, 1):
            for r in range(NC):
                v = 0.
                if r >= 1:
                    v += p1[j, c] * b[j + 1, r - 1, 1] if j < 8 else 0.
                v += (1 - p1[j, c]) * b[j + 1, r, 0]
                b[j, r, c] = v
    # b[j, r, c]: c = state before position j, r = lows still to place from j on
    out = np.zeros(8, int)
    c, r = c0, n
    for j in range(8):
        w1 = p1[j, c] * b[j + 1, r - 1, 1] if r >= 1 else 0.
        w0 = (1 - p1[j, c]) * b[j + 1, r, 0]
        x = int(rng.random() * (w0 + w1) < w1) if w0 + w1 > 0 else 0
        out[j] = x
        c = x
        r -= x
    return out


def draw_stretch2(P1, LPC, c0, M, rng):
    """P1 (nd, 8, 2) p_V tables per day; LPC (nd, 2, 9). Exact joint draw of per-day counts summing to M and arrangements.
    Returns states (nd * 8,), M used, per-day counts."""
    nd = len(P1)
    Ts = [day_T(P1[d], LPC[d]) for d in range(nd)]
    R = nd * 8 + 1
    beta = np.zeros((nd + 1, R, 2))                            # beta[d][r][c]: P(days d.. use exactly r lows | c_prev = c)
    beta[nd, 0, :] = 1.
    for d in range(nd - 1, -1, -1):
        T = Ts[d]
        for c in (0, 1):
            for n in range(NC):
                for cl in (0, 1):
                    t = T[c, n, cl]
                    if t > 0:
                        beta[d, n:, c] += t * beta[d + 1, :R - n, cl]
        s = beta[d].max()
        if s > 0:
            beta[d] /= s
    tot = beta[0, :, c0]
    Mu = int(M)
    if not tot[min(max(Mu, 0), R - 1)] > 0:
        ok = np.nonzero(tot > 0)[0]
        Mu = int(ok[np.argmin(np.abs(ok - M))])
    out = np.zeros(nd * 8, int)
    cnt = np.zeros(nd, int)
    c, r = c0, Mu
    for d in range(nd):
        T = Ts[d]
        w = np.zeros((NC, 2))
        for n in range(min(NC, r + 1)):
            for cl in (0, 1):
                w[n, cl] = T[c, n, cl] * beta[d + 1, r - n, cl]
        w = w.ravel()
        k = rng.choice(len(w), p=w / w.sum())
        n, cl = divmod(k, 2)
        out[d * 8:(d + 1) * 8] = draw_arr(P1[d], c, n, cl, rng)
        cnt[d] = n
        c, r = cl, r - n
    return out, Mu, cnt


def year_states(cm, pm, q, dm, M, rng, c_init=0, stats=None):
    """p_V2 states of one year: blocks in time order, per-day counts summing to M[b]."""
    nd = len(dm)
    X, pos, doy = x_of(q, 'V', dm)
    p1 = pm.table(X, pos, doy)[:, :, 0].reshape(nd, 8, 2)
    F0 = day_feats(q, dm, np.zeros(nd))
    F1 = day_feats(q, dm, np.ones(nd))
    LPC = np.stack([cm.logp(F0, dm), cm.logp(F1, dm)], 1)          # (nd, 2, 9)
    c = np.zeros(nd * 8, int)
    c0 = c_init
    Mu = np.zeros(NBLK, int)
    for b in range(NBLK):
        a, e = B3[b] // 8, min(B3[b + 1], nd * 8) // 8
        if e <= a:
            continue
        s, mu, _ = draw_stretch2(p1[a:e], LPC[a:e], c0, int(M[b]), rng)
        if stats is not None and mu != M[b]:
            stats['M_infeasible'] += 1
            stats['M_infeasible_absdiff'] += abs(mu - int(M[b]))
        c[a * 8:e * 8] = s
        Mu[b] = mu
        c0 = int(s[-1])
    return c, Mu


def load_pv2():
    import pickle as _pk
    import types

    class _U(_pk.Unpickler):
        def find_class(self, mod, name):
            if mod == '__main__':
                mod = 'b1.b10_pv2'
            return super().find_class(mod, name)
    pm = types.SimpleNamespace(Unpickler=_U, load=_pk.load, __name__='pickle')
    d = torch.load(f'{OUT}/b10_pv2.pt', weights_only=False, pickle_module=pm)
    return d['model']


# ------------------------------------------------------------------ main
def pv_implied(pm, q):
    """log P(n_L) per real day under p_V (no d) chained over the day, real previous state; (nd, 9)."""
    nd = q['ndays']
    _, y, dm, c = real_days(q)
    X, pos, doy = x_of(q, 'V', dm)
    p1 = pm.table(X, pos, doy)[:, :, 0].reshape(nd, 8, 2)
    cprev = np.concatenate([[0], c[:-1, 7]])
    return np.log(np.maximum(np.stack([chain_counts(p1[d], cprev[d]).sum(1) for d in range(nd)]), 1e-300))


def mtable(cs, dms):
    md = np.concatenate(dms)
    nl = np.concatenate([c.reshape(-1, 8).sum(1) for c in cs])
    out = {}
    from b1.b10_x6 import EDGES, LAB
    for a, b, lab in zip(EDGES[:-1], EDGES[1:], LAB):
        s = (md >= a) & (md < b)
        x = nl[s]
        out[lab] = dict(share=float(s.mean()), mean=float(x.mean()), p10=float(np.percentile(x, 10)), p90=float(np.percentile(x, 90)))
    out['md>5.5 & nL>=4'] = float(((md > 5.5) & (nl >= 4)).mean())
    return out


def fit():
    from b1.b4_prep import load
    from b1.b9_gen import load_models
    D = load()
    tr, ho, ev = D['yr_tr'], D['yr_ho'], [D['ev'][Y] for Y in sorted(D['ev'])]
    Xt, yt, mt = stack(tr)
    Xh, yh, mh = stack(ho)
    Xe, ye, me = stack(ev)
    R = dict(cands={})
    best = None
    for kind in ('lin', 'mlp'):
        for wd in (1e-4, 1e-2, 1e-1):
            m = CountModel(kind, wd).fit(Xt, yt, mt, Xh, yh, mh)
            r = dict(holdout=m.nll(Xh, yh, mh), eval=m.nll(Xe, ye, me), train=m.nll(Xt, yt, mt), nparam=m.nparam, epoch=m.ep)
            R['cands'][f'{kind} wd={wd}'] = r
            print(kind, wd, {k: round(v, 4) for k, v in r.items()}, flush=True)
            if best is None or r['holdout'] < best[0]:
                best = (r['holdout'], m, f'{kind} wd={wd}')
    cm = best[1]
    R['chosen'] = best[2]
    pm = load_models()[('V', False)]
    for nm, seqs, (X, y, dm) in (('holdout', ho, (Xh, yh, mh)), ('eval', ev, (Xe, ye, me))):
        lpv = np.concatenate([pv_implied(pm, q) for q in seqs])
        R[f'nll_{nm}'] = dict(pv2=cm.nll(X, y, dm), pv_implied=float(-lpv[np.arange(len(y)), y].mean()),
                              hist=float(-np.log(np.bincount(yt, minlength=NC)[y] / len(yt) + 1e-12).mean()))
        R[f'nll_{nm}_by_year'] = {}
        a = 0
        for q in seqs:
            nd = q['ndays']
            Y = int(str(q['t0'])[:4])
            R[f'nll_{nm}_by_year'][Y] = dict(pv2=cm.nll(X[a:a + nd], y[a:a + nd], dm[a:a + nd]),
                                             pv_implied=float(-lpv[a:a + nd][np.arange(nd), y[a:a + nd]].mean()))
            a += nd
    # m_d bin table of the count model alone (expected n_L per bin under the model, real days of eval + holdout)
    torch.save(dict(model=cm), f'{OUT}/b10_pv2.pt')
    json.dump(R, open(f'{OUT}/b10_pv2.json', 'w'), indent=1)
    print('chosen', R['chosen'], {k: R[k] for k in R if k.startswith('nll_') and 'by_year' not in k}, flush=True)
    print('by year', {k: R[k] for k in R if 'by_year' in k}, flush=True)


def check(nsamp=8):
    from b1.b4_prep import load
    from b1.b9_gen import load_models
    D = load()
    seqs = D['yr_tr'] + D['yr_ho'] + [D['ev'][Y] for Y in sorted(D['ev'])]
    cm = load_pv2()
    pm = load_models()[('V', False)]
    rng = np.random.default_rng(5)
    real, gv2, gv, dms_r, dms_g = [], [], [], [], []
    st = dict(M_infeasible=0, M_infeasible_absdiff=0)
    for q in seqs:
        nd = q['ndays']
        _, _, dm, c = real_days(q)
        cr = c.ravel()
        M = np.array([cr[B3[b]:min(B3[b + 1], nd * 8)].sum() for b in range(NBLK)])
        real.append(cr)
        dms_r.append(dm)
        X, pos, doy = x_of(q, 'V', dm)
        P = pm.table(X, pos, doy)
        for k in range(nsamp):
            s, _ = year_states(cm, pm, q, dm, M, rng, stats=st)
            gv2.append(s)
            dms_g.append(dm)
            cc = np.zeros(nd * 8, int)
            stt = (0, 1)
            for b in range(NBLK):
                a, e = B3[b], min(B3[b + 1], nd * 8)
                if e <= a:
                    continue
                ss, fin = block_dp(P[a:e], M[b], stt[0], stt[1], rng, 1)
                cc[a:e] = ss[0]
                stt = fin[0]
            gv.append(cc)
    R = dict(real=seq_stats(real), pv2=seq_stats(gv2), pv=seq_stats(gv), M_stats=st,
             mtable=dict(real=mtable(real, dms_r), pv2=mtable(gv2, dms_g), pv=mtable(gv, dms_g)))
    json.dump(R, open(f'{OUT}/b10_pv2_check.json', 'w'), indent=1)
    for k in ('real', 'pv2', 'pv'):
        print(k, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in R[k].items()}, flush=True)
        print('  mtable', json.dumps(R['mtable'][k]), flush=True)
    print('M', st, flush=True)


if __name__ == '__main__':
    {'fit': fit, 'check': check}[sys.argv[1]]()
