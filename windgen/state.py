"""Which 3-h blocks of a day are low (mean < 4.47 m/s). Two small networks read the daily means of days d-3 .. d+3 (as log(m / 4.47); outside the
year 0 and a missing flag), mean and spread of the 6-day segment and the season:
  pc   n_L, the number of low blocks of the day, given the last state of the day before
  pv   low or not, block by block, given the state of the block before
Training (GPU): python -m windgen.state   -> weights/state.pt; the epoch with the lowest 2019-2020 loss is kept."""
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from windgen.segments import CALM, QUICK, WEIGHTS, out

NEAR = 3                                         # days on either side


def mlp(kind):
    """pv: one logit; pc: 9 logits for n_L = 0 .. 8. Inputs: 9 numbers, 6 missing flags, sin / cos of the season, previous state (pv: + position)."""
    n = 2 * NEAR + 3 + 2 * NEAR + 2 + 1 + (8 if kind == 'pv' else 0)
    return nn.Sequential(nn.Linear(n, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1 if kind == 'pv' else 9))


def load_state_nets():
    d = torch.load(f'{WEIGHTS}/state.pt', map_location='cpu', weights_only=False)
    o = SimpleNamespace(mu=d['mu'], sd=d['sd'])
    for k in ('pv', 'pc'):
        n = mlp(k)
        n.load_state_dict(d[k])
        setattr(o, k, n.eval())
    return o


def possible_counts(m):
    """daily means (...) -> (..., 9) bool: which n_L a daily mean allows (torch). n_L = 0: mean >= 4.47; 8: mean < 4.47;
    in between: the n_L low blocks can make up for the mean being below 4.47."""
    net = 8 * (m - CALM)
    k = torch.arange(9, device=m.device, dtype=m.dtype)
    ok = (-net[..., None] < CALM * k) & (k > 0) & (k < 8)
    ok[..., 0] = net >= 0
    ok[..., 8] = (-net > 0) & (-net <= 8 * CALM)
    return ok


# ------------------------------------------------------------------ training
def day_inputs(q, dm):
    """numpy: (days, 9) neighbours, 6-day mean and spread; (days, 6) missing flags; (days, 2) season."""
    nd, ld = len(dm), np.log(np.maximum(dm, .1) / CALM)
    i = np.arange(nd)[:, None] + np.arange(-NEAR, NEAR + 1)
    ok = (i >= 0) & (i < nd)
    X = np.where(ok, ld[np.clip(i, 0, nd - 1)], 0.)
    j6 = np.minimum(np.arange(nd) // 6, len(q['h'][144]['V']) - 1)
    a = q['doya'][np.minimum(np.arange(nd) * 24 + 12, len(q['doya']) - 1)]
    return (np.concatenate([X, q['h'][144]['V'][j6][:, None], q['given'][j6, 0][:, None]], 1), np.delete(~ok, NEAR, 1).astype(float),
            np.stack([np.sin(a), np.cos(a)], 1))


def real_states(q):
    nd = q['ndays']
    return (q['h'][3]['V'][:nd * 8].reshape(nd, 8) < CALM).astype(int), q['h'][24]['V'][:nd].astype(float)


def examples(kind, years, mu, sd, dev):
    Z, Y, K = [], [], []
    for q in years:
        c, dm = real_states(q)
        X, mi, dy = day_inputs(q, dm)
        B = np.concatenate([(X - mu) / sd, mi, dy], 1)
        if kind == 'pc':
            Z.append(np.concatenate([B, np.r_[0, c[:-1, 7]][:, None]], 1)), Y.append(c.sum(1)), K.append(possible_counts(torch.tensor(dm)).numpy())
        else:
            cc = c.ravel()
            z = np.concatenate([np.repeat(B, 8, 0), np.eye(8)[np.tile(np.arange(8), len(dm))], np.r_[0, cc[:-1]][:, None]], 1)
            Z.append(z[1:]), Y.append(cc[1:]), K.append(np.zeros(len(cc) - 1))
    T = lambda a, dt: torch.tensor(np.concatenate(a), dtype=dt, device=dev)
    return T(Z, torch.float32), T(Y, torch.long), T(K, torch.bool)


def main(dev='cuda'):
    from windgen.data import load
    D = load()
    train, hold = [D['years'][y] for y in range(2005, 2019)], [D['years'][y] for y in (2019, 2020)]
    X = np.concatenate([day_inputs(q, real_states(q)[1])[0] for q in train])
    mu, sd = X.mean(0), X.std(0) + 1e-6
    o = dict(mu=mu, sd=sd)
    for kind, epochs, wd, bs in (('pv', 60, 1e-4, 1024), ('pc', 150, .1, 512)):
        (Z, y, ok), H = examples(kind, train, mu, sd, dev), examples(kind, hold, mu, sd, dev)
        torch.manual_seed(0)
        net = mlp(kind).to(dev)

        def loss(Z, y, ok):
            p = net(Z)
            return F.binary_cross_entropy_with_logits(p.squeeze(1), y.float()) if kind == 'pv' else F.cross_entropy(p.masked_fill(~ok, -1e9), y)
        opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=wd)
        best = (1e9, 0)
        for e in range(1, (2 if QUICK else epochs) + 1):
            perm = torch.randperm(len(Z), device=dev)
            for a in range(0, len(Z), bs):
                i = perm[a:a + bs]
                opt.zero_grad()
                loss(Z[i], y[i], ok[i]).backward()
                opt.step()
            with torch.no_grad():
                h = float(loss(*H))
            if h < best[0]:
                best, o[kind] = (h, e), {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        print(kind, 'holdout loss', best[0], 'epoch', best[1], flush=True)
    torch.save(o, out('state.pt'))


if __name__ == '__main__':
    main()
