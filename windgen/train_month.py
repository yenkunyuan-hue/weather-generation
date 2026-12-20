"""TopM (month -> 6-day segments) and TopJ (6-day segment -> days).
Pretraining on the 52 other sites (sites.py; one embedding per site, up to 40000 steps) -> Kasso's embedding = the mean of theirs
-> fine-tuning on Kasso with two learning rates (up to 6000 steps). Every choice by the 2019-2020 loss, step 0 of the fine-tuning included.
The calm hours are hidden in half of the training examples; the holdout loss is the mean of with and without them.
python -m windgen.train_month M | J    -> weights/topm.pt | weights/topj.pt   (weights/month_bins.pt is rewritten from the Kasso data)"""
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from windgen.data import load, six_day_of
from windgen.month import (JT, MI, MTYPES, MonthNet, block_q, block_sign, build_J, build_M, features, load_net, log_shape, mpartial, mtok, mtypes,
                           shape_tokens)
from windgen.segments import MONTH, N6, NMONTH, QUICK, out, trend_sign
from windgen.sites import SITES, load_site
from windgen.tokens import Bins, cross_entropy
from windgen.training import step as opt_step

dev = 'cuda'
T = lambda a, dt=torch.float32: torch.tensor(np.asarray(a), dtype=dt, device=dev)
SIZES = ((5, slice(0, NMONTH - 1)), (6, slice(NMONTH - 1, NMONTH)))               # segments per month block: which blocks


# ------------------------------------------------------------------ tokens and bins
def day_tokens(s):
    """TopJ tokens of one run: values, sign, trend sign."""
    g = trend_sign(s['m6'])
    return (*shape_tokens(log_shape(s['days'])[0], g), g)


def windows(s):
    """every window of 61 segments of one run, split into the 12 month blocks."""
    W = len(s['m6']) - N6 + 1
    a0 = np.arange(W)
    feat, vals, prev = np.zeros((W, NMONTH, 7)), np.zeros((W, NMONTH, 4, 6)), np.zeros((W, NMONTH, 2, 4))
    X, ok = np.zeros((W, NMONTH, len(MTYPES))), np.zeros((W, NMONTH, len(MTYPES)), bool)
    Bs = [block_q(s, a0 + MONTH[i], int(MONTH[i + 1] - MONTH[i])) for i in range(NMONTH)]
    for i, B in enumerate(Bs):
        feat[:, i] = features(B)
        for c, x in enumerate(('m', 'sd', 'k', 'sk')):
            vals[:, i, c, :B[x].shape[1]] = B[x]
        if i:
            j = a0[:, None] + MONTH[i] - 2 + np.arange(2)
            prev[:, i] = np.stack([s[x][j] for x in ('m6', 's6', 'k6', 'sk6')], -1)
    g, gK = block_sign(feat[..., 0]), block_sign(feat[..., 3])
    for i, B in enumerate(Bs):
        X[:, i], ok[:, i] = mtok(B, g[:, i], gK[:, i])
    return dict(feat=feat, X=X, ok=ok, vals=vals, g=g, gK=gK, prev=prev)


def fit_bins(runs):
    """token bins from the Kasso training years."""
    W = [windows(s) for s in runs]
    X, ok = (np.concatenate([w[k] for w in W]) for k in ('X', 'ok'))
    M = {(t, n): Bins.fit(X[:, sel, MI[t]].ravel()[ok[:, sel, MI[t]].ravel()]) for n, sel in SIZES for t in mtypes(n) if not t.endswith('S')}
    tau = np.concatenate([day_tokens(s)[0] for s in runs])
    return dict(M=M, J={f'T{k + 1}': Bins.fit(tau[:, k]) for k in range(4)})


# ------------------------------------------------------------------ examples
class PoolM:
    types = MTYPES

    def __init__(self, sites, bins):
        """sites: one list of runs per site."""
        D = [(k, windows(s)) for k, runs in enumerate(sites) for s in runs]
        cat = lambda k: np.concatenate([w[k] for _, w in D])
        X = cat('X')
        c, f = np.zeros(X.shape, np.int8), np.full(X.shape, -100, np.int8)
        for n, sel in SIZES:
            for t in mtypes(n):
                x = X[:, sel, MI[t]]
                if t.endswith('S'):
                    c[:, sel, MI[t]] = x
                else:
                    c[:, sel, MI[t]], f[:, sel, MI[t]] = (a.reshape(x.shape) for a in bins['M'][(t, n)].index(x.ravel()))
        self.X, self.ok, self.c, self.f = T(X), T(cat('ok'), torch.bool), T(c, torch.int8), T(f, torch.int8)
        self.feat, self.vals, self.prev, self.g, self.gK = (T(cat(k)) for k in ('feat', 'vals', 'prev', 'g', 'gK'))
        self.sid = T(np.concatenate([np.full(len(w['g']), k) for k, w in D]), torch.long)
        self.N = len(self.sid)
        self.known = {}
        for n in (5, 6):
            v = torch.zeros(len(MTYPES), dtype=torch.bool, device=dev)
            for t in mtypes(n):
                self.known[(t, n)] = v.clone()
                v[MI[t]] = True

    def batch(self, t, n, w, i, keep):
        kn = self.known[(t, n)][None].expand(len(w), -1)
        x, mask, cond = build_M(self.feat[w], i, n, self.X[w, i], kn, mpartial(self.vals[w, i].unbind(1), kn, n), self.prev[w, i], i > 0, self.g[w, i],
                                self.gK[w, i], keep, MI[t])
        ok = self.ok[w, i, MI[t]]
        return x[ok], mask[ok], cond[ok], self.c[w, i, MI[t]][ok].long(), self.f[w, i, MI[t]][ok].long(), self.sid[w][ok]

    def sample(self, t, m, gen):
        """m random examples: month blocks evenly (tokens that only the block of 6 segments has: the last block)."""
        both, last = (t, 5) in self.known, NMONTH - 1
        w = torch.randint(0, self.N, (m,), device=dev, generator=gen)
        i = torch.randint(0, NMONTH, (m,), device=dev, generator=gen) if both else torch.full((m,), last, device=dev)
        keep = (torch.rand(m, device=dev, generator=gen) < .5).float()
        o = [self.batch(t, n, w[s], i[s], keep[s]) for n, s in ((5, i < last), (6, i == last)) if s.any()]
        return [torch.cat(z) for z in zip(*o)]

    def holdout(self, t, keep, nmax=4096):
        g = torch.Generator(device=dev).manual_seed(0)
        for n, sel in SIZES:
            if (t, n) in self.known:
                ii = torch.arange(NMONTH, device=dev)[sel]
                tot = self.N * len(ii)
                k = torch.arange(tot, device=dev) if tot <= nmax else torch.randint(0, tot, (nmax,), device=dev, generator=g)
                yield self.batch(t, n, torch.div(k, len(ii), rounding_mode='floor'), ii[k % len(ii)], torch.full((len(k),), float(keep), device=dev))


class PoolJ:
    types = JT

    def __init__(self, sites, bins):
        st = load()['norm']
        S, sid = [s for runs in sites for s in runs], [k for k, runs in enumerate(sites) for _ in runs]
        tok = [day_tokens(s) for s in S]
        n = max(len(s['m6']) for s in S)
        P = lambda L: T(np.stack([np.pad(a, [(0, n - len(a))] + [(0, 0)] * (a.ndim - 1)) for a in L]))
        self.S = dict({k: P([s[k] for s in S]) for k in ('m6', 's6', 'k6', 'doy', 'days')}, g=P([t[2] for t in tok]),
                      zs6=P([(s['s6'] - st.g_mu[0]) / st.g_sd[0] for s in S]), zsk6=P([(s['sk6'] - st.g_mu[1]) / st.g_sd[1] for s in S]))
        self.tau = P([t[0] for t in tok])
        cum = lambda k: T(np.stack([np.pad(np.r_[0, np.cumsum(s[k])], (0, n - len(s[k])), mode='edge') for s in S]), torch.float64)
        self.calm, self.hours = cum('calm'), cum('hrs')
        self.n6, self.sid = T([len(s['m6']) for s in S], torch.long), T(sid, torch.long)
        self.b = T(np.concatenate([np.full(len(s['m6']), k) for k, s in enumerate(S)]), torch.long)
        self.j = T(np.concatenate([np.arange(len(s['m6'])) for s in S]), torch.long)
        tau, sg = (np.concatenate([t[k] for t in tok]) for k in (0, 1))
        self.N = len(sg)
        self.cf = {f'T{k + 1}': [T(a, torch.long) for a in bins['J'][f'T{k + 1}'].index(tau[:, k])] for k in range(4)}
        self.cf['S5'] = [T(sg > 0, torch.long), torch.full((self.N,), -100, device=dev)]

    def batch(self, t, r, keep, gen, drop=None):
        """the month block around a segment is random: 5 segments, or 6 with probability 1 / 12."""
        b, j, Q = self.b[r], self.j[r], len(r)
        L = torch.where(torch.rand(Q, device=dev, generator=gen) < 1 / 12, 6, 5)
        o = (torch.rand(Q, device=dev, generator=gen) * L).long()
        a = torch.minimum((j - o).clamp(min=0), self.n6[b] - L)
        C = (self.calm[b, a + L] - self.calm[b, a]) / (4 * (self.hours[b, a + L] - self.hours[b, a])).clamp_min(1)
        pos = torch.stack([(j - a).float() / 5, (L == 6).float()], -1)
        c, f = self.cf[t]
        return (*build_J(self.S, b, j, self.n6[b], self.tau[b, j], JT.index(t), C.float(), keep, pos, drop), c[r], f[r], self.sid[b])

    def sample(self, t, m, gen):
        r = torch.randint(0, self.N, (m,), device=dev, generator=gen)
        keep = (torch.rand(m, device=dev, generator=gen) < .5).float()
        return self.batch(t, r, keep, gen, (torch.rand(m, device=dev, generator=gen) < .1).float())

    def holdout(self, t, keep, nmax=16384):
        g = torch.Generator(device=dev).manual_seed(0)
        r = torch.arange(self.N, device=dev) if self.N <= nmax else torch.randint(0, self.N, (nmax,), device=dev, generator=g)
        for rr in r.split(8192):
            yield self.batch(t, rr, torch.full((len(rr),), float(keep), device=dev), g)


# ------------------------------------------------------------------ training
def loss_of(net, P, t, batch, site):
    """site: use this embedding for every example (None: the example's own site)."""
    x, mask, cond, c, f, sid = batch
    a, b, _ = cross_entropy(*net(x, mask, cond, torch.full_like(c, P.types.index(t)), c, sid if site is None else torch.full_like(sid, site)), c, f)
    return a + b


@torch.no_grad()
def evaluate(net, P, site=None):
    net.eval()
    r = []
    for t in P.types:
        for keep in (0, 1):
            s = m = 0.
            for z in P.holdout(t, keep):
                if len(z[3]):
                    s, m = s + float(loss_of(net, P, t, z, site)) * len(z[3]), m + len(z[3])
            r.append(s / max(m, 1))
    net.train()
    return float(np.mean(r))


def fit(name, net, train, hold, lr, steps, every, patience, path, site=None):
    """AdamW, 8 token types x 256 examples per step; keeps the weights with the lowest holdout loss. -> that loss"""
    torch.manual_seed(0)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=.01)
    gen, rng = torch.Generator(device=dev).manual_seed(1), np.random.default_rng(1)
    t0, at, best, it = time.time(), 0, evaluate(net, hold, site), 0
    torch.save(net.state_dict(), path)
    print(name, 'step 0 holdout', best, flush=True)
    while it < steps and it - at < patience:
        it += 1
        loss = 0
        for k in rng.integers(0, len(train.types), 8):
            t = train.types[k]
            loss = loss + loss_of(net, train, t, train.sample(t, 256, gen), site) / 8
        opt_step(opt, net.parameters(), loss)
        if it % every == 0:
            h = evaluate(net, hold, site)
            print(name, 'step', it, f'{time.time() - t0:.0f}s holdout', h, flush=True)
            if h < best:
                best, at = h, it
                torch.save(net.state_dict(), path)
    return best


def with_kasso(kind, path):
    """the pretrained network with one more site embedding, the mean of the others."""
    net = load_net(kind, path, dev)
    w = net.e_site.weight.data
    net.e_site = nn.Embedding(len(w) + 1, w.shape[1]).to(dev)
    net.e_site.weight.data.copy_(torch.cat([w, w.mean(0, keepdim=True)]))
    net.site = len(w)
    return net


def main(kind):
    D = load()
    kasso = {k: [six_day_of(q) for q in D[k]] for k in ('train', 'holdout')}
    bins = fit_bins(kasso['train'])
    torch.save({m: {k: (b.e, b.fe) for k, b in v.items()} for m, v in bins.items()}, out('month_bins.pt'))
    Pool, name = dict(M=PoolM, J=PoolJ)[kind], f'top{kind.lower()}'
    sites = [load_site(n) for n in (SITES[:2] if QUICK else SITES)]
    torch.manual_seed(0)
    net = MonthNet(kind, len(sites)).to(dev)
    pre = out(f'start/{name}.pt')
    fit(f'{name} pretraining', net, *(Pool([s[k] for s in sites], bins) for k in ('train', 'holdout')), 3e-4, *((40, 20, 2500) if QUICK else (40000, 250, 2500)), pre)
    tr, ho = (Pool([kasso[k]], bins) for k in ('train', 'holdout'))
    r = {}
    for lr in (1e-4, 3e-5):
        net = with_kasso(kind, pre)
        r[lr] = fit(f'{name} lr {lr:g}', net, tr, ho, lr, *((40, 20, 1500) if QUICK else (6000, 100, 1500)), out(f'start/{name}_{lr:g}.pt'), net.site)
    lr = min(r, key=r.get)
    print(name, 'chosen lr', lr, 'holdout', r[lr], flush=True)
    torch.save(torch.load(out(f'start/{name}_{lr:g}.pt'), map_location='cpu'), out(f'{name}.pt'))


if __name__ == '__main__':
    main(sys.argv[1])
