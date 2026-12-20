"""B6 step 0: diurnal base model M (small MLP, CPU) for the three lower wind splits 1 d -> 12 h -> 6 h -> 3 h.

y = logit(f), f = left child mean / (2 parent mean) clipped [1e-3, 1 - 1e-3];  y | x ~ N(mu, sigma^2),
mu = logit(f_base) + M_0(x), log sigma = log sigma0[level] + M_1(x)  (last layer zero-init -> start = B3 coordinates,
sigma0 = per-level residual std on the train years).  Loss: Gaussian NLL, batches stratified by season (equal).
Writes b1/out/b6_site_stats.json (shared normalisers), b6_M.pt, b6_step0.json / .md.
"""
import json
import time

import numpy as np
import torch
import torch.nn as nn

from b1.b3core import FB_LO, FB_HI, F_EPS
from b1.baseline import SEAS
from b1.prep import OUT, load

LEVELS = (24, 12, 6)                 # parent kinds of the three splits
SLOT0 = {24: 0, 12: 1, 6: 3}         # slot one-hot offset: 1 + 2 + 4 = 7
import os
MV = int(os.environ.get('B6_MV', 1))        # 2: + slot one-hot x doy sin/cos (1st, 2nd) products (28)
NF = 3 + 7 + 4 + 4 + 3 + (28 if MV >= 2 else 0)     # 3: + those 28 also linear (skip) into mu / log sigma
SFX = '' if MV == 1 else f'_v{MV}'
SNAMES = ['DJF', 'MAM', 'JJA', 'SON']
torch.set_num_threads(8)


def logit(x):
    return np.log(x / (1 - x))


def series(q):
    """contiguous V at 24 / 12 / 6 / 3 h and the series start."""
    return {K: q['h'][K]['V'].astype(np.float64) for K in (24, 12, 6, 3)}, q['t0']


def site_stats(tr):
    V = [series(q)[0] for q in tr]
    v = np.concatenate([q['v'] for q in tr])
    d = np.concatenate([x[24] for x in V])
    s6 = np.concatenate([x[24][:len(x[24]) // 6 * 6].reshape(-1, 6).std(1) for x in V])
    st = dict(v_mean=float(v.mean()), d_std=float(d.std()), s6_mean=float(s6.mean()),
              sig_l={str(K): float(np.concatenate([np.diff(x[K]) for x in V]).std()) for K in (24, 12, 6, 3)})
    st['sig_d'] = st['sig_l']['24']
    return st


def nbrs(Vp):
    return np.r_[Vp[:1], Vp[:-1]], np.r_[Vp[1:], Vp[-1:]]


def fbase(Vp):
    pL, pR = nbrs(Vp)
    ok = Vp > 0
    return np.where(ok, .5 - (pR - pL) / (16 * np.where(ok, Vp, 1)), .5).clip(FB_LO, FB_HI)


def feats(K, Vp, V24, t0, st):
    """features of every split at parent level K (parent series Vp, real/reconstructed daily means V24)."""
    n = len(Vp)
    per = 24 // K
    i = np.arange(n)
    day = i // per
    st0 = t0 + (i * K).astype('timedelta64[h]')
    yr = st0.astype('datetime64[Y]')
    doy = (st0 + np.timedelta64(K // 2, 'h') - yr.astype('datetime64[h]')).astype(np.float64) / (24 * 365.25)
    a = 2 * np.pi * doy
    nd = len(V24) // 6 * 6
    m6 = np.repeat(V24[:nd].reshape(-1, 6).mean(1), 6)
    s6 = np.repeat(V24[:nd].reshape(-1, 6).std(1), 6)
    m6, s6 = np.r_[m6, np.full(len(V24) - nd, m6[-1])], np.r_[s6, np.full(len(V24) - nd, s6[-1])]
    pL, pR = nbrs(Vp)
    sl = st['sig_l'][str(K)]
    X = np.zeros((n, NF))
    X[:, LEVELS.index(K)] = 1
    X[i, 3 + SLOT0[K] + i % per] = 1
    X[:, 10:14] = np.stack([np.sin(a), np.cos(a), np.sin(2 * a), np.cos(2 * a)], 1)
    X[:, 14] = Vp / st['v_mean']
    X[:, 15] = V24[day] / st['v_mean']
    X[:, 16] = m6[day] / st['v_mean']
    X[:, 17] = s6[day] / st['d_std']
    X[:, 18:21] = np.stack([(Vp - pL) / sl, (pR - Vp) / sl, (pL - 2 * Vp + pR) / sl], 1)
    if MV >= 2:
        X[:, 21:49] = (X[:, 3:10, None] * X[:, None, 10:14]).reshape(n, 28)
    mon = st0.astype('datetime64[M]').astype(np.int64) % 12
    hour = (st0.astype(np.int64) % 24)
    return X, logit(fbase(Vp)), mon, hour, SLOT0[K] + i % per


def rows(qs, st):
    out = []
    for q in qs:
        V, t0 = series(q)
        for K in LEVELS:
            Vp, Vc = V[K], V[K // 2]
            X, lb, mon, hour, slot = feats(K, Vp, V[24], t0, st)
            ok = Vp > 0
            y = logit(np.clip(Vc[0::2][:len(Vp)] / (2 * np.where(ok, Vp, 1)), F_EPS, 1 - F_EPS))
            out.append(dict(X=X[ok], lb=lb[ok], y=y[ok], mon=mon[ok], slot=slot[ok],
                            lev=np.full(ok.sum(), LEVELS.index(K))))
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


class M(nn.Module):
    def __init__(self, ls0, w=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(NF, w), nn.GELU(), nn.Linear(w, w), nn.GELU(), nn.Linear(w, 2))
        nn.init.zeros_(self.net[-1].weight), nn.init.zeros_(self.net[-1].bias)
        self.register_buffer('ls0', torch.tensor(ls0, dtype=torch.float32))
        if MV == 3:
            self.skip = nn.Linear(28, 2)
            nn.init.zeros_(self.skip.weight), nn.init.zeros_(self.skip.bias)

    def forward(self, X, lb):
        o = self.net(X)
        if hasattr(self, 'skip'):
            o = o + self.skip(X[:, 21:49])
        return lb + o[:, 0], self.ls0[X[:, :3].argmax(1)] + o[:, 1]


def nll(mu, ls, y):
    return ls + .5 * ((y - mu) / ls.exp()) ** 2 + .5 * np.log(2 * np.pi)


def T(a):
    return torch.tensor(a, dtype=torch.float32)


def lev_nll(R, mu, ls):
    e = nll(T(mu), T(ls), T(R['y'])).numpy()
    return {f'{LEVELS[l]}->{LEVELS[l] // 2}': float(e[R['lev'] == l].mean()) for l in range(3)} | {'all': float(e.mean())}


def train(Rtr, Rho, ls0, steps=8000, bs=512, seed=0, amp_err=None, tol=.002):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = M(ls0)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    pools = [np.where(SEAS[Rtr['mon']] == s)[0] for s in range(4)]
    Xt, Lt, Yt = T(Rtr['X']), T(Rtr['lb']), T(Rtr['y'])
    Xh, Lh, Yh = T(Rho['X']), T(Rho['lb']), T(Rho['y'])
    best, log, states = (1e9, -1, None), [], []
    for it in range(steps + 1):
        if it % 100 == 0:
            m.eval()
            with torch.no_grad():
                h = nll(*m(Xh, Lh), Yh).mean().item()
            log.append((it, h))
            states.append({k: v.clone() for k, v in m.state_dict().items()})
            if h < best[0]:
                best = (h, it, {k: v.clone() for k, v in m.state_dict().items()})
            m.train()
        if it == steps:
            break
        idx = np.concatenate([rng.choice(p, bs // 4) for p in pools])
        loss = nll(*m(Xt[idx], Lt[idx]), Yt[idx]).mean()
        opt.zero_grad(), loss.backward(), opt.step(), sched.step()
    sel = None
    if amp_err is not None:          # among steps within tol of the best holdout NLL: diurnal amplitude closest to real
        cand = [(k, it_) for k, (it_, h) in enumerate(log) if h <= best[0] + tol]
        errs = []
        for k, it_ in cand:
            m.load_state_dict(states[k])
            m.eval()
            errs.append((amp_err(m), it_, k))
        e, it_, k = min(errs)
        sel = dict(n_cand=len(cand), steps=[c[1] for c in cand], errs=[round(x[0], 4) for x in errs], chosen=it_, nll=log[k][1], best_nll=best[0], best_step=best[1])
        m.load_state_dict(states[k])
        m.eval()
        return m, it_, log, sel
    m.load_state_dict(best[2])
    m.eval()
    return m, best[1], log, sel


def predict(m, X, lb):
    with torch.no_grad():
        mu, ls = m(T(X), T(lb))
    return mu.numpy().astype(np.float64), ls.numpy().astype(np.float64)


def recon3(m, V24, t0, st, use_m=True):
    """centre-value reconstruction 24 -> 3 h (residual 0) from daily means."""
    V = {24: V24}
    for K in LEVELS:
        X, lb, *_ = feats(K, V[K], V24, t0, st)
        f = 1 / (1 + np.exp(-(predict(m, X, lb)[0] if use_m else lb)))
        c = np.zeros(2 * len(V[K]))
        c[0::2], c[1::2] = 2 * V[K] * f, 2 * V[K] * (1 - f)
        V[K // 2] = c
    return V[3]


def diurnal(V3, t0):
    """amplitude (max - min) of the mean daily 3 h curve per season."""
    nd = len(V3) // 8
    D = V3[:nd * 8].reshape(nd, 8)
    mon = (t0 + (np.arange(nd) * 24).astype('timedelta64[h]')).astype('datetime64[M]').astype(np.int64) % 12
    return [D[SEAS[mon] == s] for s in range(4)]


def season_amp(blocks):
    """blocks: list over series of [4 arrays (ndays_s, 8)] -> amplitude per season."""
    out = []
    for s in range(4):
        D = np.concatenate([b[s] for b in blocks])
        out.append(float(np.ptp(D.mean(0))))
    return out


def main():
    t_start = time.time()
    d = load()
    tr = d['tr'][:1]                     # one contiguous phase per set (phase 0); 6 phases would repeat the same days
    ho = d['ho'][:1]
    ev = [d['ev'][Y] for Y in sorted(d['ev'])]
    for q in ev:                         # drop the 2025 + 1 day / non-leap padding
        nd = q['ndays']
        q['h'] = {K: dict(V=q['h'][K]['V'][:nd * 24 // K]) for K in (24, 12, 6, 3)}
    st = site_stats(tr)
    if MV == 1:
        json.dump(st, open(f'{OUT}/b6_site_stats.json', 'w'), indent=1)
    Rtr, Rho, Rev = rows(tr, st), rows(ho, st), rows(ev, st)
    print('rows train / holdout / eval', len(Rtr['y']), len(Rho['y']), len(Rev['y']), flush=True)

    # (i) B3 base, one constant sigma per level (MLE on train)
    res = Rtr['y'] - Rtr['lb']
    ls0 = [float(np.log(res[Rtr['lev'] == l].std())) for l in range(3)]
    base = lambda R: (R['lb'], np.array(ls0)[R['lev']])
    # (iii) reference lookup: Gaussian of the residual y - logit(f_base) per level x month x slot (train)
    key = lambda R: R['lev'] * 1000 + R['mon'] * 10 + R['slot']
    kt = key(Rtr)
    tab = {k: (res[kt == k].mean(), np.log(res[kt == k].std())) for k in np.unique(kt)}
    look = lambda R: (R['lb'] + np.array([tab[k][0] for k in key(R)]), np.array([tab[k][1] for k in key(R)]))

    def amp_err(mm):
        b_r, b_m = [], []
        for q in ho:
            V, t0 = series(q)
            b_r.append(diurnal(V[3], t0)), b_m.append(diurnal(recon3(mm, V[24], t0, st), t0))
        return float(np.mean([abs(a / b - 1) for a, b in zip(season_amp(b_m), season_amp(b_r))]))

    m, best_it, log, selinfo = train(Rtr, Rho, ls0, amp_err=amp_err if MV == 3 else None)
    print('step selection', selinfo, flush=True)
    npar = sum(p.numel() for p in m.parameters())
    torch.save(dict(sd=m.state_dict(), ls0=ls0, best=best_it, mv=MV, nf=NF), f'{OUT}/b6_M{SFX}.pt')
    print('M params', npar, 'best step', best_it, 'train time', round(time.time() - t_start), flush=True)

    out = dict(site_stats=st, params=npar, best_step=best_it, log=log, ls0=ls0, selection=selinfo)
    for name, R in (('holdout', Rho), ('eval', Rev)):
        out[f'nll_{name}'] = {'base_const_sigma': lev_nll(R, *base(R)), 'M': lev_nll(R, *predict(m, R['X'], R['lb'])),
                              'lookup_month_slot': lev_nll(R, *look(R))}

    # 0.2 calibration and 0.4 sigma by season x slot (holdout + eval)
    Rc = {k: np.concatenate([Rho[k], Rev[k]]) for k in Rho}
    mu, ls = predict(m, Rc['X'], Rc['lb'])
    z = np.abs(Rc['y'] - mu) / np.exp(ls)
    sea = SEAS[Rc['mon']]
    cal, sig = {}, {}
    for s in range(4):
        for sl in range(7):
            k = (sea == s) & (Rc['slot'] == sl)
            cal[f'{SNAMES[s]}/{sl}'] = (round(float((z[k] < .6745).mean()), 3), round(float((z[k] < 1.6449).mean()), 3))
            sig[f'{SNAMES[s]}/{sl}'] = round(float(np.exp(ls[k]).mean()), 3)
    out['calib_50_90'], out['sigma_mean'] = cal, sig

    # 0.5 mean share f by season x slot (real holdout + eval) and M centre share sigmoid(mu)
    fr, fm = {}, {}
    for s in range(4):
        for sl in range(7):
            k = (sea == s) & (Rc['slot'] == sl)
            fr[f'{SNAMES[s]}/{sl}'] = round(float((1 / (1 + np.exp(-Rc['y'][k]))).mean()), 4)
            fm[f'{SNAMES[s]}/{sl}'] = round(float((1 / (1 + np.exp(-mu[k]))).mean()), 4)
    out['share_real'], out['share_M_centre'] = fr, fm

    # 0.3 implied diurnal amplitude (centre values, residual 0), holdout + eval years, real daily means
    blk = {'real': [], 'M': [], 'B3_base': []}
    for q in ho + ev:
        V, t0 = series(q)
        blk['real'].append(diurnal(V[3], t0))
        blk['M'].append(diurnal(recon3(m, V[24], t0, st), t0))
        blk['B3_base'].append(diurnal(recon3(m, V[24], t0, st, use_m=False), t0))
    am = {k: season_amp(v) for k, v in blk.items()}
    bt = {'real_train': [], 'M_train': []}
    for q in tr:
        V, t0 = series(q)
        bt['real_train'].append(diurnal(V[3], t0)), bt['M_train'].append(diurnal(recon3(m, V[24], t0, st), t0))
    am.update({k: season_amp(v) for k, v in bt.items()})
    am['M_train/real_train'] = [a / b for a, b in zip(am['M_train'], am['real_train'])]
    bh = {'real_ho': [], 'M_ho': []}
    for q in ho:
        V, t0 = series(q)
        bh['real_ho'].append(diurnal(V[3], t0)), bh['M_ho'].append(diurnal(recon3(m, V[24], t0, st), t0))
    am.update({k: season_amp(v) for k, v in bh.items()})
    am['M_ho/real_ho'] = [a / b for a, b in zip(am['M_ho'], am['real_ho'])]
    out['diurnal_amp'] = am | {'M/real': [a / b for a, b in zip(am['M'], am['real'])],
                               'B3_base/real': [a / b for a, b in zip(am['B3_base'], am['real'])]}
    out['curve'] = {k: [np.concatenate([b[s] for b in v]).mean(0).round(3).tolist() for s in range(4)]
                    for k, v in blk.items()}
    out['sec'] = time.time() - t_start
    json.dump(out, open(f'{OUT}/b6_step0{SFX}.json', 'w'), indent=1)
    for k in ('nll_holdout', 'nll_eval', 'diurnal_amp'):
        print(k, json.dumps(out[k]), flush=True)
    print('calib', json.dumps(cal))
    print('sigma', json.dumps(sig))
    print('share real', json.dumps(fr))
    print('share M', json.dumps(fm))
    print('sec', round(out['sec']))


if __name__ == '__main__':
    main()
