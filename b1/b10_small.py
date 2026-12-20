"""B10 -c variant: small coarse-only models for the day token (inputs n_L, m_d) and the piece tokens (+ piece length l_k and the
total length of the run the piece belongs to). 32 coarse bins only; at sampling the fine bin is uniform inside the coarse bin.
Model: MLP (one-hot n_L, log(m_d / u) [, l_k / 8, log run length]) -> 32, weight decay, early stopping on holdout CE.
Compared on the holdout coarse CE with the unconditional coarse histogram (train, add-0.5) and ln 32.
python -m b1.b10_small   -> b1/out/b10_small.pt, b1/out/b10_small.json
"""
import json
import math
import pickle

import numpy as np
import torch
import torch.nn as nn

from b1.b10_wday import run_coords
from b1.b10core import U, encode_day, encode_day_seg, site10
from b1.prep import OUT

NB = 32


def feat_day(nL, m):
    oh = np.eye(9)[nL]
    return np.concatenate([oh, np.log(np.maximum(m, .1) / U)[:, None]], 1).astype(np.float32)


def feat_piece(nL, m, l, rl):
    return np.concatenate([feat_day(nL, m), (l / 8)[:, None], (np.log(np.maximum(rl, 1)) / 4)[:, None]], 1).astype(np.float32)


def collect(seqs, bins, DM):
    day, lowp, highp = [], [], []
    for q in seqs:
        nd = q['ndays']
        v3 = q['h'][3]['V'][:nd * 8].astype(float)
        c = (v3 < U).astype(int)
        tot, _, _ = run_coords(c)
        x = v3.reshape(nd, 8)
        for i in range(nd):
            en = encode_day_seg(x[i], DM)
            nL, m = en['nL'], en['m']
            if np.isfinite(en['t']):
                day.append((nL, m, bins['t'].cf(np.array([np.clip(en['t'], 0, 1)]))[0][0]))
            for k, (s, l, st) in enumerate(en['pcs']):
                if np.isfinite(en['P'][k]):
                    key = 'Pl' if st else 'Ph'
                    cc = bins[key].cf(np.array([np.clip(en['P'][k], 0, 1)]))[0][0]
                    (lowp if st else highp).append((nL, m, l, tot[8 * i + s], cc))
    return day, lowp, highp


def fit(Xtr, ytr, Xho, yho, seed=0):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(Xtr.shape[1], 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, NB))
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-2)
    Xt, yt, Xh, yh = map(torch.tensor, (Xtr, ytr, Xho, yho))
    best, bst = 1e9, None
    for ep in range(400):
        perm = torch.randperm(len(Xt))
        for k in range(0, len(Xt), 256):
            b = perm[k:k + 256]
            loss = nn.functional.cross_entropy(net(Xt[b]), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            lv = float(nn.functional.cross_entropy(net(Xh), yh))
        if lv < best:
            best, bst = lv, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(bst)
    return net.eval(), best


def hist_ce(ytr, yho):
    h = np.bincount(ytr, minlength=NB) + .5
    h = h / h.sum()
    return float(-np.log(h[yho]).mean())


def main():
    from b1.b4_prep import load
    D = load()
    DM = site10()['DM']
    bins = pickle.load(open(f'{OUT}/b10_bins.pkl', 'rb'))
    tr = collect(D['yr_tr'], bins, DM)
    ho = collect(D['yr_ho'], bins, DM)
    R, sd = dict(ln32=math.log(32)), {}
    for name, k in (('day', 0), ('Pl', 1), ('Ph', 2)):
        a, b = np.array(tr[k], float), np.array(ho[k], float)
        ytr, yho = a[:, -1].astype(np.int64), b[:, -1].astype(np.int64)
        if name == 'day':
            Xtr, Xho = feat_day(a[:, 0].astype(int), a[:, 1]), feat_day(b[:, 0].astype(int), b[:, 1])
        else:
            Xtr, Xho = feat_piece(a[:, 0].astype(int), a[:, 1], a[:, 2], a[:, 3]), feat_piece(b[:, 0].astype(int), b[:, 1], b[:, 2], b[:, 3])
        net, ce = fit(Xtr, ytr, Xho, yho)
        R[name] = dict(small_ce=ce, hist_ce=hist_ce(ytr, yho), n_train=len(ytr), n_holdout=len(yho))
        sd[name] = net.state_dict()
        print(name, R[name], flush=True)
    torch.save(sd, f'{OUT}/b10_small.pt')
    json.dump(R, open(f'{OUT}/b10_small.json', 'w'), indent=1)


def load_small(dev):
    sd = torch.load(f'{OUT}/b10_small.pt', map_location=dev)
    out = {}
    for name, nin in (('day', 10), ('Pl', 12), ('Ph', 12)):
        net = nn.Sequential(nn.Linear(nin, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, NB)).to(dev)
        net.load_state_dict(sd[name])
        out[name] = net.eval()
    return out


if __name__ == '__main__':
    main()
