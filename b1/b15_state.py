"""State layer: which 3-h segments are low (< 4.47 m/s). Two small MLPs (64-64) that read the daily means d-3 .. d+3 (log(m / CALM); outside the
calendar year 0 plus a missing flag), the 6-d mean and spread, and the day of year:
  pc   number of low segments of the day given the previous day's last state
  pv   low / high of each segment given the previous segment
Kasso 2005-2018, AdamW, pv 60 epochs wd 1e-4, pc 150 epochs wd 0.1, lr 3e-3; the epoch with the lowest 2019-2020 loss is kept."""
import json
import os
import pickle
import time

import numpy as np
import torch
import torch.nn.functional as F

from b1.b10_gen import feas_k
from b1.b10_pv2 import NC, chain_counts
from b1.b10core import site10
from b1.b4core import BSEG, NBLK, SU
from b1.b9_state import cd_of
from b1.b15core import ODIR
from b1.core import CALM

MDIR = f'{ODIR}/m' if not os.environ.get('B15_SMOKE') else f'{ODIR}/smk/m'


# ------------------------------------------------------------------ inputs
def nbr(ld, k):
    """(nd, 2k+1) log daily means d-k..d+k (0 outside) and (nd, 2k) missing flags of the neighbours."""
    nd = len(ld)
    i = np.arange(nd)[:, None] + np.arange(-k, k + 1)
    ok = (i >= 0) & (i < nd)
    X = np.where(ok, ld[np.clip(i, 0, nd - 1)], 0.)
    return X, (~ok)[:, [j for j in range(2 * k + 1) if j != k]].astype(float)


def day_inputs(q, dm, k):
    """continuous (nd, 2k+3): neighbours, m6, s6; flags (nd, 2k); doy angles of the day."""
    nd = len(dm)
    X, mi = nbr(np.log(np.maximum(dm, .1) / CALM), k)
    j6 = np.minimum(np.arange(nd) // 6, len(q['h'][144]['V']) - 1)
    ang = q['doya'][np.minimum(np.arange(nd) * 24 + 12, len(q['doya']) - 1)]
    return np.concatenate([X, q['h'][144]['V'][j6][:, None], q['given'][j6, 0][:, None]], 1), mi, np.stack([np.sin(ang), np.cos(ang)], 1)


class NB:
    """normaliser + nets of one seed: pv(x, pos, c_prev) and pc(x, c_prev)."""

    def __init__(self, k, mu, sd, DM):
        self.k, self.mu, self.sd, self.DM = k, mu, sd, DM

    def net(self, mod):
        p = len(self.mu) + 2 * self.k + 2 + 1 + (8 if mod == 'pv' else 0)
        return torch.nn.Sequential(torch.nn.Linear(p, 64), torch.nn.SiLU(), torch.nn.Linear(64, 64), torch.nn.SiLU(),
                                   torch.nn.Linear(64, 1 if mod == 'pv' else NC))

    def base(self, q, dm):
        X, mi, dy = day_inputs(q, dm, self.k)
        return np.concatenate([(X - self.mu) / self.sd, mi, dy], 1)

    def z_pc(self, B, cprev):
        return np.concatenate([B, np.asarray(cprev, float)[:, None]], 1).astype(np.float32)

    def z_pv(self, B8, pos, cp):
        return np.concatenate([B8, np.eye(8)[pos], np.asarray(cp, float)[:, None]], 1).astype(np.float32)

    # -------- tables of one year
    @torch.no_grad()
    def tables(self, q, dm):
        """P1 (nd, 8, 2) = p(low | position, previous state), LPC (nd, 2, 9) = log P(n | previous day's last state)."""
        nd = len(dm)
        B = self.base(q, dm)
        B8 = np.repeat(B, 16, 0)
        pos, cp = np.tile(np.repeat(np.arange(8), 2), nd), np.tile([0, 1], nd * 8)
        P1 = torch.sigmoid(self.pv(torch.tensor(self.z_pv(B8, pos, cp))).squeeze(1)).numpy().astype(float).reshape(nd, 8, 2)
        mk = torch.tensor(feas_k(dm, self.DM))
        LPC = np.stack([torch.log_softmax(self.pc(torch.tensor(self.z_pc(B, np.full(nd, c)))).masked_fill(~mk, -1e9), 1).numpy().astype(float)
                        for c in (0, 1)], 1)
        return P1, LPC


def real_c(q):
    nd = q['ndays']
    V = q['h'][3]['V'][:nd * 8].reshape(nd, 8)
    return (V < CALM).astype(int), q['h'][24]['V'][:nd].astype(float)


def state_nll(tab, seqs):
    """nats per 3 h step of the real states: -[log P(n_d | c_prev) + log P_chain(states of the day | c_prev, n_d)] / 8, per year."""
    out = []
    for q in seqs:
        c, dm = real_c(q)
        P1, LPC = tab(q, dm)
        s = sn = 0.
        cp = 0
        for d in range(len(dm)):
            n = int(c[d].sum())
            lp, x = 0., cp
            for j in range(8):
                p = P1[d, j, x]
                lp += np.log(max(p if c[d, j] else 1 - p, 1e-300))
                x = c[d, j]
            a = -LPC[d, cp, n]
            s += a - (lp - np.log(max(chain_counts(P1[d], cp)[n].sum(), 1e-300)))
            sn += a
            cp = c[d, 7]
        out.append((s / (8 * len(dm)), sn / (8 * len(dm))))
    return dict(total=float(np.mean([o[0] for o in out])), count_part=float(np.mean([o[1] for o in out])), per_year=[o[0] for o in out])


# ------------------------------------------------------------------ training
def train_nb(seed, ks=(3,)):
    from b1.b4_prep import load
    dev = os.environ.get('B1_DEV', 'cuda')
    D = load()
    tr, ho, ev = D['yr_tr'], D['yr_ho'], [D['ev'][Y] for Y in sorted(D['ev'])]
    os.makedirs(MDIR, exist_ok=True)
    for k in ks:
        f = f'{MDIR}/nb{k}_s{seed}'
        if os.path.exists(f'{f}.json'):
            print(f, 'already done', flush=True)
            continue
        t0 = time.time()
        inp = [day_inputs(q, real_c(q)[1], k)[0] for q in tr]
        X = np.concatenate(inp)
        N = NB(k, X.mean(0), X.std(0) + 1e-6, site10()['DM'])
        R = dict(seed=seed, k=k)

        def arr(seqs, mod):
            Z, Y, K = [], [], []
            for q in seqs:
                c, dm = real_c(q)
                B = N.base(q, dm)
                if mod == 'pc':
                    Z.append(N.z_pc(B, np.r_[0, c[:-1, 7]])), Y.append(c.sum(1)), K.append(feas_k(dm, N.DM))
                else:
                    cc = c.ravel()
                    cp, _ = cd_of(cc)
                    Z.append(N.z_pv(np.repeat(B, 8, 0), np.tile(np.arange(8), len(dm)), cp)[1:]), Y.append(cc[1:]), K.append(np.zeros(len(cc) - 1))
            T = lambda a, dt: torch.tensor(np.concatenate(a), dtype=dt, device=dev)
            return T(Z, torch.float32), T(Y, torch.long), T(K, torch.bool)
        for mod, ep, wd, bs in (('pv', 60, 1e-4, 1024), ('pc', 150, .1, 512)):
            if os.environ.get('B15_SMOKE'):
                ep = 2
            (Z, y, Mk), (Zh, yh, Mh) = arr(tr, mod), arr(ho, mod)
            torch.manual_seed(seed)
            net = N.net(mod).to(dev)

            def loss(Z, y, Mk):
                o = net(Z)
                return F.binary_cross_entropy_with_logits(o.squeeze(1), y.float()) if mod == 'pv' else F.cross_entropy(o.masked_fill(~Mk, -1e9), y)
            opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=wd)
            best, log = (1e9, None, 0), []
            for e in range(1, ep + 1):
                perm = torch.randperm(len(Z), device=dev)
                for a in range(0, len(Z), bs):
                    i = perm[a:a + bs]
                    l = loss(Z[i], y[i], Mk[i])
                    opt.zero_grad()
                    l.backward()
                    opt.step()
                with torch.no_grad():
                    h = float(loss(Zh, yh, Mh))
                log.append(h)
                if h < best[0]:
                    best = (h, {a: v.detach().cpu().clone() for a, v in net.state_dict().items()}, e)
            n2 = N.net(mod)
            n2.load_state_dict(best[1])
            setattr(N, mod, n2.eval())
            R[mod] = dict(hold=best[0], epoch=best[2], log=log, params=sum(p.numel() for p in n2.parameters()))
        pickle.dump(dict(k=k, mu=N.mu, sd=N.sd, pv=N.pv.state_dict(), pc=N.pc.state_dict()), open(f'{f}.pkl', 'wb'))
        for nm, s in (('hold', ho), ('eval', ev), ('train', tr)):
            R[f'nll_{nm}'] = state_nll(N.tables, s)
        R['sec'] = time.time() - t0
        json.dump(R, open(f'{f}.json', 'w'), indent=1, default=float)
        print('nb', k, 's', seed, {m: (round(R[m]['hold'], 4), R[m]['epoch']) for m in ('pv', 'pc')},
              {n: round(R[f'nll_{n}']['total'], 4) for n in ('hold', 'eval', 'train')}, f'{R["sec"]:.0f}s', flush=True)


def load_nb(seed, k=3):
    d = pickle.load(open(f'{MDIR}/nb{k}_s{seed}.pkl', 'rb'))
    N = NB(k, d['mu'], d['sd'], site10()['DM'])
    for m in ('pv', 'pc'):
        n = N.net(m)
        n.load_state_dict(d[m])
        setattr(N, m, n.eval())
    return N
# ------------------------------------------------------------------ M_b from the block calm (no knob)


def calm_blocks(q):
    """C_b: SU * real calendar calm hours per month block (integers)."""
    nd = q['ndays']
    c = (q['v'][:nd * 24] < CALM)
    return np.array([SU * int(c[BSEG[b] * 144:min(BSEG[b + 1] * 144, nd * 24)].sum()) for b in range(NBLK)])
