"""B8 section 3: q_L, the long-lull lookahead, and the S2 tilt (section 4).

State of a synthetic year at layer l (0 top 6 d -> 1 d, 1 = 1 d -> 12 h, 2 = 12 h -> 6 h, 3 = 6 h -> 3 h) right after the token at
parent position i: every 3 h position holds the finest mean known then (child level for parents <= i, parent level after; the
generation order is the whole year at one layer, then the next layer). Input window = the month block of parent i +- 2 days
(16 x 3 h), padded to W = 320. Channels: F / 10, 1{F < CALM}, resolution one-hot (6 d, 1 d, 12 h, 6 h, 3 h), valid, in-block,
doy sin / cos, layer one-hot (4). Output: categorical over L48_b classes 0, [1-4], [5-8], ..., [117-120], >= 121 (32).

python -m b1.b8_q train      GP3 (b1/out/b8_gp3_*.npz), rows 0-179 train / 180-199 holdout -> b8_qL.pt, b8_qL.json (acceptance)
python -m b1.b8_q theta      S2 tilt theta on phi = (L48_b, 1{L48_b > 0}): real train blocks vs GP3 blocks -> b8_theta.json
"""
import glob
import json
import math
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from b1.b4core import BSEG, NBLK
from b1.b4_gen import BLK6
from b1.b8_l48 import block_L
from b1.core import CALM
from b1.prep import OUT

dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NC, W, PAD = 32, 320, 16
B3 = BSEG * 48
KS = (144, 24, 12, 6, 3)
RI = {K: n for n, K in enumerate(KS)}
LAYERS = ((24, 144), (12, 24), (6, 12), (3, 6))         # (child, parent) hours
CH = 15
LO = np.array([0] + [4 * c - 3 for c in range(1, 31)] + [121])
HI = np.array([0] + [4 * c for c in range(1, 31)] + [288])


def cls_of(L):
    L = np.asarray(L)
    return np.where(L <= 0, 0, np.where(L >= 121, 31, (L + 3) // 4)).astype(np.int64)


def up(V, K, n3):
    """(N, nK) level values -> (N, n3) per 3 h position."""
    return V.repeat_interleave(K // 3, 1)[:, :n3]


def win_idx(blk):
    """(Nb,) block ids -> (Nb, W) 3 h indices (may be out of range), in-block mask, slot mask."""
    blk = torch.as_tensor(blk, device=dev)
    b3 = torch.as_tensor(B3, device=dev)
    st = b3[blk] - PAD
    ln = b3[blk + 1] - b3[blk] + 2 * PAD
    ar = torch.arange(W, device=dev)
    idx = st[:, None] + ar[None]
    slot = ar[None] < ln[:, None]
    inb = (ar[None] >= PAD) & (ar[None] < ln[:, None] - PAD)
    return idx, inb, slot


def feat(F, res, valid, inb, doy, layer):
    """F, res (long), valid, inb, doy: (N, W); layer (N,) -> (N, CH, W)."""
    N = F.shape[0]
    x = torch.zeros(N, CH, W, device=F.device)
    x[:, 0] = F / 10
    x[:, 1] = (F < CALM).float()
    x[:, 2:7] = Fn.one_hot(res, 5).permute(0, 2, 1).float()
    x[:, 7] = valid.float()
    x[:, 8] = inb.float()
    x[:, 9] = torch.sin(2 * math.pi * doy)
    x[:, 10] = torch.cos(2 * math.pi * doy)
    x[:, 11:15] = Fn.one_hot(layer, 4).float()[:, :, None]
    x[:, :7] *= valid[:, None].float()
    return x


def state_feat(U, nd3, layer, i, blk, cand=None):
    """U (N, 5, n3) level values per 3 h (rows = states); nd3 (N,) calendar length in 3 h; layer, i, blk (N,) long.
    State after parent i at that layer. cand: optional (N, C, m) child values for the parent i positions (m = Kp / 3 entries
    per 3 h, already expanded) -> features (N * C, CH, W); else (N, CH, W)."""
    N, _, n3 = U.shape
    Kc = torch.tensor([c for c, _ in LAYERS], device=dev)[layer]
    Kp = torch.tensor([p for _, p in LAYERS], device=dev)[layer]
    rc = torch.tensor([RI[c] for c, _ in LAYERS], device=dev)[layer]
    rp = torch.tensor([RI[p] for _, p in LAYERS], device=dev)[layer]
    idx, inb, slot = win_idx(blk)
    valid = slot & (idx >= 0) & (idx < nd3[:, None])
    ic = idx.clamp(0, n3 - 1)
    a0 = i * Kp // 3                                    # first 3 h position of parent i
    lim = (i + 1) * Kp // 3
    Fc = U[torch.arange(N, device=dev)[:, None], rc[:, None], ic]
    Fp = U[torch.arange(N, device=dev)[:, None], rp[:, None], ic]
    known = idx < lim[:, None]
    F = torch.where(known, Fc, Fp)
    res = torch.where(known, rc[:, None].expand(-1, W), rp[:, None].expand(-1, W))
    doy = ic.float() / nd3[:, None].float()
    x = feat(F, res, valid, inb, doy, layer)
    if cand is None:
        return x
    C, m = cand.shape[1], cand.shape[2]
    off = a0 - (idx[:, 0])                                # window slot of parent i's first 3 h position
    X = x[:, None].expand(-1, C, -1, -1).clone()
    sl = off[:, None] + torch.arange(m, device=dev)[None]  # (N, m)
    v = cand.float()
    vm = valid.gather(1, sl.clamp(0, W - 1)).float()[:, None]
    ar = torch.arange(N, device=dev)
    X[ar[:, None, None], torch.arange(C, device=dev)[None, :, None], 0, sl[:, None]] = v / 10 * vm
    X[ar[:, None, None], torch.arange(C, device=dev)[None, :, None], 1, sl[:, None]] = (v < CALM).float() * vm
    return X.reshape(N * C, CH, W)


class QL(nn.Module):
    def __init__(self, h=48, dil=(1, 2, 4, 8, 16, 32, 64, 1, 2, 4)):
        super().__init__()
        self.inp = nn.Conv1d(CH, h, 1)
        self.blocks = nn.ModuleList([nn.Sequential(nn.GELU(), nn.Conv1d(h, h, 3, padding=d, dilation=d), nn.GELU(), nn.Conv1d(h, h, 1))
                                     for d in dil])
        self.head = nn.Sequential(nn.Linear(3 * h + 4, 96), nn.GELU(), nn.Linear(96, NC))

    def forward(self, x):
        valid, inb = x[:, 7:8], x[:, 8:9]
        h = self.inp(x)
        for b in self.blocks:
            h = (h + b(h)) * valid
        m = inb.sum(-1).clamp_min(1)
        mean = (h * inb).sum(-1) / m
        mx = h.masked_fill(inb == 0, -1e4).max(-1).values
        sm = (h * inb).sum(-1) / 100
        return torch.log_softmax(self.head(torch.cat([mean, mx, sm, x[:, 11:15, 0]], 1)), -1)

    @torch.no_grad()
    def dist(self, X, chunk=4096):
        return torch.cat([self(X[a:a + chunk]) for a in range(0, len(X), chunk)])


def load_ql(path=None):
    ck = torch.load(path or f'{OUT}/b8_qL.pt', map_location=dev)
    m = QL().to(dev)
    m.load_state_dict(ck['state'])
    m.eval()
    return m, ck


# ------------------------------------------------------------------ GP3 data
def load_gp3():
    fs = sorted(glob.glob(f'{OUT}/b8_gp3_*.npz'))
    Zs = [np.load(f) for f in fs]
    Z = {k: np.concatenate([z[k] for z in Zs]) for k in Zs[0].files}
    return Z, fs


def gp3_tensors(Z, D):
    yrs = D['yr_tr']
    nd = np.array([yrs[k]['ndays'] for k in Z['year_idx']])
    n3 = Z['V3'].shape[1]
    U = torch.stack([up(torch.tensor(Z[f'V{K}'], dtype=torch.float32), K, n3) for K in KS], 1).to(dev)
    L48 = np.stack([block_L(Z['V3'][k], nd[k]) for k in range(len(nd))])
    return U, torch.tensor(nd * 8, device=dev), L48, nd


def npos(layer, nd):
    return (nd * 24 + LAYERS[layer][1] - 1) // LAYERS[layer][1]


def all_states(rows, nd, layers=(0, 1, 2, 3)):
    """every (row, layer, i) state of the given rows (calendar part only)."""
    R, L, I = [], [], []
    for r in rows:
        for l in layers:
            n = npos(l, nd[r])
            R.append(np.full(n, r)), L.append(np.full(n, l)), I.append(np.arange(n))
    return np.concatenate(R), np.concatenate(L), np.concatenate(I)


def blk_of(layer, i):
    Kp = np.array([p for _, p in LAYERS])[layer]
    return BLK6[np.minimum(i * Kp // 144, 60)]


def batch(U, nd3, L48, r, l, i):
    blk = blk_of(l, i)
    t = lambda a: torch.as_tensor(a, device=dev)
    X = state_feat(U[t(r)], nd3[t(r)], t(l), t(i), t(blk))
    y = torch.as_tensor(cls_of(L48[r, blk]), device=dev)
    return X, y


def quant_cls(lp, q):
    cdf = lp.exp().cumsum(-1)
    return (cdf < q).sum(-1).clamp(max=NC - 1)


def accept(model, U, nd3, L48, rows, nd, hist_lp):
    """per layer: NLL vs histogram, 50 / 90 % central coverage, P(L48 > 0) calibration (10 bins, ECE)."""
    out = {}
    for l in range(4):
        r, ll, ii = all_states(rows, nd, (l,))
        lps, ys = [], []
        for a in range(0, len(r), 8192):
            X, y = batch(U, nd3, L48, r[a:a + 8192], ll[a:a + 8192], ii[a:a + 8192])
            lps.append(model.dist(X)), ys.append(y)
        lp, y = torch.cat(lps), torch.cat(ys)
        nll = float(-lp.gather(1, y[:, None]).mean())
        hl = hist_lp[None].expand_as(lp)
        nllh = float(-hl.gather(1, y[:, None]).mean())
        cov = {}
        for nm, (qa, qb) in (('50', (.25, .75)), ('90', (.05, .95))):
            for tag, P in (('model', lp), ('hist', hl)):
                lo, hi = quant_cls(P, qa), quant_cls(P, qb)
                cov[f'{nm}_{tag}'] = float(((y >= lo) & (y <= hi)).float().mean())
        p = 1 - lp[:, 0].exp()
        pos = (y > 0).float()
        bins = torch.clamp((p * 10).long(), max=9)
        rel = []
        ece = 0.
        for b in range(10):
            m = bins == b
            if m.any():
                rel.append([b / 10, int(m.sum()), float(p[m].mean()), float(pos[m].mean())])
                ece += float(m.float().mean()) * abs(float(p[m].mean()) - float(pos[m].mean()))
        brier = float(((p - pos) ** 2).mean())
        bh = 1 - float(hist_lp[0].exp())
        out[['top', 's3', 's4', 's5'][l]] = dict(n=len(y), nll=nll, nll_hist=nllh, cov=cov, p_pos_ece=ece, brier=brier,
                                                brier_hist=float(((bh - pos) ** 2).mean()), reliability=rel)
    return out


def train(steps=12000, bs=512, lr=2e-3, seed=0):
    from b1.b4_prep import load
    t0 = time.time()
    torch.manual_seed(seed)
    D = load()
    Z, fs = load_gp3()
    U, nd3, L48, nd = gp3_tensors(Z, D)
    N = len(nd)
    ntr = int(round(N * .9))
    tr, ho = np.arange(ntr), np.arange(ntr, N)
    print('GP3', fs, 'rows', N, 'train', ntr, 'holdout', N - ntr, 'L48>0 share', round(float((L48 > 0).mean()), 3),
          'mean', round(float(L48.mean()), 2), flush=True)
    cnt = np.bincount(cls_of(L48[tr]).ravel(), minlength=NC) + .5
    hist_lp = torch.tensor(np.log(cnt / cnt.sum()), dtype=torch.float32, device=dev)
    model = QL().to(dev)
    npar = sum(p.numel() for p in model.parameters())
    print('params', npar, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=.05)
    rng = np.random.default_rng(seed)
    # fixed holdout subsample for model selection (2000 states per layer)
    sel = []
    for l in range(4):
        r, ll, ii = all_states(ho, nd, (l,))
        k = rng.choice(len(r), min(2000, len(r)), replace=False)
        sel.append((r[k], ll[k], ii[k]))
    Xs = [batch(U, nd3, L48, *s) for s in sel]
    best, best_state, hist = 1e9, None, []
    for step in range(1, steps + 1):
        model.train()
        l = rng.integers(0, 4, bs)
        r = rng.choice(tr, bs)
        i = np.floor(rng.random(bs) * npos(l, nd[r])).astype(int)
        X, y = batch(U, nd3, L48, r, l, i)
        loss = Fn.nll_loss(model(X), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        sch.step()
        if step % 500 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                ho_l = [float(Fn.nll_loss(model.dist(x), y_)) for x, y_ in Xs]
            m = float(np.mean(ho_l))
            hist.append(dict(step=step, train=float(loss), holdout=ho_l, holdout_mean=m))
            if m < best:
                best, best_state = m, {k: v.detach().clone() for k, v in model.state_dict().items()}
            print('step', step, 'loss', round(float(loss), 4), 'holdout', [round(x, 4) for x in ho_l], f'{time.time() - t0:.0f}s', flush=True)
    model.load_state_dict(best_state)
    model.eval()
    acc = accept(model, U, nd3, L48, ho, nd, hist_lp)
    for k, v in acc.items():
        print('accept', k, 'nll', round(v['nll'], 4), 'hist', round(v['nll_hist'], 4), 'cov', {a: round(b, 3) for a, b in v['cov'].items()},
              'ece', round(v['p_pos_ece'], 4), 'brier', round(v['brier'], 4), 'hist', round(v['brier_hist'], 4), flush=True)
    torch.save(dict(state=best_state, params=npar, hist_lp=hist_lp.cpu(), lo=LO, hi=HI,
                    open_mean=float(L48[L48 >= 121].mean()) if (L48 >= 121).any() else 140.), f'{OUT}/b8_qL.pt')
    json.dump(dict(params=npar, rows=N, train_rows=ntr, best_holdout=best, history=hist, accept=acc, time=time.time() - t0,
                   gp3_L48_mean=float(L48.mean()), gp3_L48_pos=float((L48 > 0).mean())), open(f'{OUT}/b8_qL.json', 'w'), indent=1)
    print('done', f'{time.time() - t0:.0f}s', flush=True)


# ------------------------------------------------------------------ S2 tilt
def phi2(L):
    L = np.asarray(L, float)
    return np.stack([L, (L > 0).astype(float)], -1)


def fit_theta(Lr, Lg, Lr_ho, Lg_ho, lams=(1e-4, 1e-3, 1e-2, 1e-1)):
    """tilt on standardised phi (mean / std of the real blocks). Returns dict with raw-unit theta and the chosen lam."""
    from b1.b6_w import J_of, fit_lin
    Pr, Pg = phi2(Lr), phi2(Lg)
    mu, sd = Pr.mean(0), Pr.std(0).clip(1e-6)
    z = lambda P: (P - mu) / sd
    res = {}
    for lam in lams:
        w, b = fit_lin(z(Pr), z(Pg), 'tilt', lam)
        lw = lambda P: np.clip(z(P) @ w + b, -math.log(20), math.log(20))
        res[lam] = (J_of(lw(phi2(Lr_ho)), lw(phi2(Lg_ho))), w, b)
    lam = max(res, key=lambda k: res[k][0])
    J, w, b = res[lam]
    th = w / sd
    return dict(lam=lam, J_holdout=J, theta=th.tolist(), b=float(b - (mu / sd) @ w), w_std=w.tolist(), mu=mu.tolist(), sd=sd.tolist(),
                J_all={str(k): v[0] for k, v in res.items()})


def tilt_logw(theta, b, L):
    return np.clip(phi2(L) @ np.asarray(theta) + b, -math.log(20), math.log(20))


def weighted_means(theta, b, Lg):
    w = np.exp(tilt_logw(theta, b, Lg))
    w = w / w.mean()
    P = phi2(Lg)
    return (P * w[:, None]).mean(0).tolist(), P.mean(0).tolist()


def theta_main():
    from b1.b4_prep import load
    D = load()
    Z, _ = load_gp3()
    _, _, L48, nd = gp3_tensors(Z, D)
    N = len(nd)
    ntr = int(round(N * .9))
    Lr = np.concatenate([block_L(q['h'][3]['V'], q['ndays']) for q in D['yr_tr']])
    Lrh = np.concatenate([block_L(q['h'][3]['V'], q['ndays']) for q in D['yr_ho']])
    R = fit_theta(Lr, L48[:ntr].ravel(), Lrh, L48[ntr:].ravel())
    wm, gm = weighted_means(R['theta'], R['b'], L48.ravel())
    R.update(phi_names=['L48_b', '1{L48_b>0}'], phi_real_train=phi2(Lr).mean(0).tolist(), phi_gen_gp3=gm, phi_gen_weighted=wm,
             phi_real_holdout=phi2(Lrh).mean(0).tolist(), round=1)
    json.dump(R, open(f'{OUT}/b8_theta.json', 'w'), indent=1)
    print(json.dumps(R, indent=1), flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'train':
        train()
    elif sys.argv[1] == 'theta':
        theta_main()
