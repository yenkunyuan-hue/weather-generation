"""B15 supplement 2, section 3: the small network of R-top-W. Daily means of a month block + doy -> hourly calm hours of the block
(normal: mean = sum over days of 24 sigmoid(a_d), variance = sum over days of softplus(c_d), both from a shared per-day MLP that reads
log(dm / CALM) of days d-1, d, d+1 inside the block and the block's doy).
Data: free chain (A upper levels without calm, K lower chain, no re-runs), source years 2005-2018 only, 15 samples each.
python -m b1.b15r_w data      -> b1/out/b15r/gen/FULL_s0-off-A_s0_w15.npz
python -m b1.b15r_w train     -> b1/out/b15r/m/w.pt, w.json
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from b1.b15core import BSEG, NBLK
from b1.core import CALM
from b1.prep import OUT

SMOKE = bool(os.environ.get('B15S_SMOKE'))
RD = f'{OUT}/b15r' + ('/smk' if SMOKE else '')
F0 = 'FULL_s0-off-A_s0_w15'


def data():
    import b1.b15s_gen as S
    S.GDIR = f'{RD}/gen'
    os.makedirs(S.GDIR, exist_ok=True)
    g0 = S.groups
    S.groups = lambda g: ((list(range(2005, 2019)), 15) if not SMOKE else ([2005, 2006], 2)) if g == 'w15' else g0(g)
    # start seed of its own (evaluation columns use 7 + 1000 seed + row)
    b = S.GEN.batch
    S.GEN.batch = lambda col, seed, seqs, T2, gs, depth='FULL', free=False: b(col, seed, seqs, T2, gs + 777000, depth, free)
    S.run_year('s0-off-A', 0, 'w15')


class WNet(nn.Module):
    def __init__(self, h=32):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(10, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2))

    def forward(self, dm, nd, doy):
        """dm (B, 36) daily means (zero-padded), nd (B,) days, doy (B,) angle -> mean, sd of the calm hours."""
        B = len(dm)
        ok = (torch.arange(36, device=dm.device)[None] < nd[:, None]).float()
        l = torch.log(dm.float().clamp_min(.1) / CALM) * ok
        p, q = F.pad(l, (1, 1)), F.pad(ok, (1, 1))
        e = lambda a: a[:, None].expand(B, 36)
        s, c = torch.sin(doy).float(), torch.cos(doy).float()
        x = torch.stack([l, p[:, :-2], p[:, 2:], q[:, :-2], q[:, 2:], l ** 2, e(s), e(c), e(2 * s * c), e(c * c - s * s)], -1)
        o = self.f(x)
        return (24 * torch.sigmoid(o[..., 0]) * ok).sum(1), ((F.softplus(o[..., 1]) + .05) * ok).sum(1).sqrt()


def nll(m, s, y):
    return (.5 * ((y - m) / s) ** 2 + torch.log(s)).mean()


def tab(Z, years):
    """(rows x 12): dm (36), nd, doy, C, row id."""
    nd = np.repeat(Z['ndays'], int(Z['nsamp']))
    yy = np.repeat(Z['years'], int(Z['nsamp']))
    o = dict(dm=[], nd=[], doy=[], C=[], row=[], yb=[])
    for r in range(len(nd)):
        for b in range(NBLK):
            a, e = BSEG[b] * 6, min(BSEG[b + 1] * 6, nd[r])
            x = np.zeros(36)
            x[:e - a] = Z['V24'][r, a:e]
            o['dm'].append(x), o['nd'].append(e - a), o['doy'].append(2 * np.pi * ((a + e) / 2) / 365.25)
            o['C'].append((Z['v'][r, a * 24:e * 24] < CALM).sum()), o['row'].append(r), o['yb'].append((int(yy[r]), b))
    return {k: np.array(v) for k, v in o.items()}


def train():
    dev = 'cuda'
    torch.manual_seed(0)
    Z = np.load(f'{RD}/gen/{F0}.npz')
    assert max(Z['years']) <= 2018
    D = tab(Z, Z['years'])
    ho = np.isin(D['row'], np.random.default_rng(0).permutation(D['row'].max() + 1)[:max(1, (D['row'].max() + 1) // 10)])
    t = lambda k, m: torch.tensor(D[k][m], dtype=torch.float32, device=dev)
    A, H = ([t(k, m) for k in ('dm', 'nd', 'doy', 'C')] for m in (~ho, ho))
    net = WNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    best, bs, log, sd = 1e9, 0, [], None
    for step in range(1, 6001):
        i = torch.randint(0, len(A[0]), (256,), device=dev)
        l = nll(*net(*(x[i] for x in A[:3])), A[3][i])
        opt.zero_grad(), l.backward(), opt.step()
        if step % 50 == 0:
            with torch.no_grad():
                h = float(nll(*net(*H[:3]), H[3]))
            log.append((step, float(l), h))
            if h < best:
                best, bs, sd = h, step, {k: v.clone() for k, v in net.state_dict().items()}
            if step - bs >= 1000:
                break
    net.load_state_dict(sd)
    with torch.no_grad():
        m, s = net(*H[:3])
    e = (m - H[3]).cpu().numpy()
    # baselines on the same held-out samples: only mu_b (linear in mu_b, mu_b^2, doy harmonics)
    X = lambda q: torch.stack([torch.ones_like(q[1]), (q[0].sum(1) / q[1]), (q[0].sum(1) / q[1]) ** 2, torch.sin(q[2]), torch.cos(q[2]), torch.sin(2 * q[2]), torch.cos(2 * q[2])], 1).double()
    w = torch.linalg.lstsq(X(A), (A[3] / A[1]).double()[:, None]).solution
    eb = ((X(H) @ w)[:, 0] * H[1] - H[3]).cpu().numpy()
    yb = {}
    for k, c in zip(D['yb'][~ho], D['C'][~ho]):
        yb.setdefault(tuple(k), []).append(c)
    gm = D['C'].mean()
    ey = np.array([np.mean(yb.get(tuple(k), [gm])) for k in D['yb'][ho]]) - D['C'][ho]
    st = lambda x: dict(rmse=float(np.sqrt((x ** 2).mean())), mae=float(abs(x).mean()), p50=float(np.median(abs(x))), p90=float(np.percentile(abs(x), 90)), bias=float(x.mean()))
    R = dict(step=bs, n_train=int((~ho).sum()), n_hold=int(ho.sum()), net=st(e), only_mu=st(eb), mean_of_other_samples_same_year_month=st(ey), mean_sd=float(s.mean()),
             z_rms=float(np.sqrt(np.mean((e / s.cpu().numpy()) ** 2))), hold_nll=best)
    os.makedirs(f'{RD}/m', exist_ok=True)
    torch.save(net.state_dict(), f'{RD}/m/w.pt')
    json.dump(dict(R, log=log), open(f'{RD}/m/w.json', 'w'), indent=1)
    print(json.dumps(R), flush=True)


if __name__ == '__main__':
    globals()[sys.argv[1]]()
