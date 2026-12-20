"""B15 training (GPU): TopM (month -> 6 d), TopJ (6 d -> 1 d, log coordinates), K+nb state models.

Bases: K = Kasso 2005-2018 only; A = pretraining on the ALL sites (2005-2018, equal weight, site token, early stop on their
2019-2020 loss) -> Kasso token = mean of the site tokens -> fine-tune on Kasso (lr grid and steps by the Kasso holdout 2019-2020).
Budgets / optimiser of B12 (pre: 40000 steps, every 250, patience 2500, lr 3e-4; Kasso: 6000, every 100, patience 1500;
K lr 3e-4, ft lrs 1e-4 / 3e-5). Token bins and input normalisation: Kasso training years. Calm condition dropout 0.5 (no guidance);
the selection score is the mean of the CE with and without calm, mean over token types.
python -m b1.b15_train data NAME...        slim arrays of the sites (CPU)      -> b1/out/b15/data/NAME.pkl
python -m b1.b15_train bins                Kasso bins of TopM / TopJ (CPU)     -> b1/out/b15/bins.pkl
python -m b1.b15_train top M|J K|A SEED    -> b1/out/b15/m/{M|J}_{K|A}_s{SEED}.pt / .json
python -m b1.b15_train nb SEED             p_V / p_V2 with the daily means d-3..d+3 and the d-1..d+1 control
"""
import json
import os
import pickle
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from b1.b15core import (BSEG, JT, MI, MTYPES, N6, NBLK, ODIR, SiteTop, add_kasso, block_q, build_J, build_M, fit_bins, g6, load_net,
                        log_shape, mpartial, mtok, mtypes, save_net, sgn, shape_tokens, slim)
from b1.core import NB

dev = os.environ.get('B1_DEV', 'cuda')
MDIR, DDIR = f'{ODIR}/m', f'{ODIR}/data'
SMOKE = bool(os.environ.get('B15_SMOKE'))
if SMOKE:
    MDIR = f'{ODIR}/smk/m'
KASSO = 'Kasso'
NCAT, PER = 8, 256
PRE = dict(maxstep=40000, every=250, patience=2500, lr=3e-4)
FT = dict(maxstep=6000, every=100, patience=1500)
K_LR, FT_LR = 3e-4, (1e-4, 3e-5)
if SMOKE:
    PRE.update(maxstep=40, every=20)
    FT.update(maxstep=40, every=20)


def jdump(o, f):
    os.makedirs(os.path.dirname(f), exist_ok=True)
    tmp = f'{f}.{os.getpid()}'
    json.dump(o, open(tmp, 'w'), indent=1, default=float)
    os.replace(tmp, f)


# ------------------------------------------------------------------ data
def make_data(name):
    from b1.b13_data import load_site
    d = load_site(name)
    out = dict(name=name, tr=[slim(q) for q in d['tr']], ho=[slim(q) for q in d['ho']])
    assert all(np.datetime64(q['t0']) + np.timedelta64(len(q['m6']) * 144, 'h') <= np.datetime64('2021-01-01T00') for q in out['tr'] + out['ho'])
    os.makedirs(DDIR, exist_ok=True)
    tmp = f'{DDIR}/{name}.pkl.{os.getpid()}'
    pickle.dump(out, open(tmp, 'wb'))
    os.replace(tmp, f'{DDIR}/{name}.pkl')
    print(name, [len(q['m6']) for q in out['tr']], [len(q['m6']) for q in out['ho']], flush=True)


def load_slim(name):
    return pickle.load(open(f'{DDIR}/{name}.pkl', 'rb'))


def st_():
    from b1.b4_prep import load
    return load()['st']


def seg_tokens(s):
    """TopJ tokens of one slim sequence: tau (n6, 4), sign (n6,), g."""
    g = g6(s['m6'])
    w, b = log_shape(s['days'])
    tau, sg = shape_tokens(w, g)
    return tau, sg, g, b


def win_g(mu):
    """mu (W, 12) -> orientation signs (W, 12) from the neighbouring blocks inside the window."""
    l = np.concatenate([mu[:, :1], mu[:, :-1]], 1)
    r = np.concatenate([mu[:, 1:], mu[:, -1:]], 1)
    return sgn(r - l)


def windows(s):
    """every 61-segment window of one slim sequence -> dict of arrays (W, 12, ...) (tau1 already oriented)."""
    n = len(s['m6'])
    W = n - N6 + 1
    a0 = np.arange(W)
    feat = np.zeros((W, NBLK, 7))
    X, ok = np.zeros((W, NBLK, len(MTYPES))), np.zeros((W, NBLK, len(MTYPES)), bool)
    vals = np.zeros((W, NBLK, 4, 6))
    Bs = []
    for i in range(NBLK):
        L = int(BSEG[i + 1] - BSEG[i])
        B = block_q(s, a0 + BSEG[i], L)
        Bs.append(B)
        feat[:, i] = np.stack([B['mu'], B['sig'], B['C'], B['K'], B['sigK'], np.sin(B['doy']), np.cos(B['doy'])], 1)
        for c, x in enumerate(('m', 'sd', 'k', 'sk')):
            vals[:, i, c, :L] = B[x]
    g, gK = win_g(feat[..., 0]), win_g(feat[..., 3])
    for i in range(NBLK):
        X[:, i], ok[:, i] = mtok(Bs[i], g[:, i], gK[:, i])
    prev = np.zeros((W, NBLK, 2, 4))
    for i in range(1, NBLK):
        jj = a0[:, None] + BSEG[i] - 2 + np.arange(2)
        prev[:, i] = np.stack([s[x][jj] for x in ('m6', 's6', 'k6', 'sk6')], -1)
    return dict(feat=feat, X=X, ok=ok, vals=vals, g=g, gK=gK, prev=prev)


def coarse_fine(b, x):
    c = b.coarse(x)
    return c, b.fine(x, c)


def make_bins():
    d = load_slim(KASSO)
    W = [windows(s) for s in d['tr']]
    cat = lambda k: np.concatenate([w[k] for w in W])
    X, ok = cat('X'), cat('ok')
    bM = {}
    for n, sel in ((5, slice(0, 11)), (6, slice(11, 12))):
        for t in mtypes(n):
            if t.endswith('S'):
                continue
            x, o = X[:, sel, MI[t]].ravel(), ok[:, sel, MI[t]].ravel()
            bM[(t, n)] = fit_bins(x[o])
    T = [seg_tokens(s) for s in d['tr']]
    tau = np.concatenate([t[0] for t in T])
    bJ = {f'T{k + 1}': fit_bins(tau[:, k]) for k in range(4)}
    os.makedirs(ODIR, exist_ok=True)
    pickle.dump(dict(M=bM, J=bJ), open(f'{ODIR}/bins.pkl', 'wb'))
    print('bins', len(bM), len(bJ), 'windows', X.shape, flush=True)


def load_bins():
    return pickle.load(open(f'{ODIR}/bins.pkl', 'rb'))


T_ = lambda a, dt=torch.float32: torch.tensor(np.asarray(a), dtype=dt, device=dev)


class PoolM:
    def __init__(self, names, part, bins):
        D, sid = [], []
        for k, nm in enumerate(names):
            for s in load_slim(nm)[part]:
                D.append(windows(s))
                sid += [k] * len(D[-1]['feat'])
        cat = lambda k: np.concatenate([w[k] for w in D])
        X, ok = cat('X'), cat('ok')
        c, f = np.zeros(X.shape, np.int8), np.full(X.shape, -100, np.int8)
        for n, sel in ((5, slice(0, 11)), (6, slice(11, 12))):
            for t in mtypes(n):
                x = X[:, sel, MI[t]]
                if t.endswith('S'):
                    c[:, sel, MI[t]] = x
                else:
                    a, b = coarse_fine(bins['M'][(t, n)], x.ravel())
                    c[:, sel, MI[t]], f[:, sel, MI[t]] = a.reshape(x.shape), b.reshape(x.shape)
        self.X, self.ok = T_(X), T_(ok, torch.bool)
        self.c, self.f = T_(c, torch.int8), T_(f, torch.int8)
        self.feat, self.vals, self.prev = T_(cat('feat')), T_(cat('vals')), T_(cat('prev'))
        self.g, self.gK = T_(cat('g')), T_(cat('gK'))
        self.sid = T_(sid, torch.long)
        self.N = len(sid)
        self.types = MTYPES
        self.ord = {n: {t: k for k, t in enumerate(mtypes(n))} for n in (5, 6)}
        self.known = {}
        for n in (5, 6):
            for k, t in enumerate(mtypes(n)):
                v = torch.zeros(len(MTYPES), dtype=torch.bool, device=dev)
                for u in mtypes(n)[:k]:
                    v[MI[u]] = True
                self.known[(t, n)] = v

    def batch(self, t, n, w, i, keep):
        kn = self.known[(t, n)][None].expand(len(w), -1)
        vals = self.vals[w, i].unbind(1)
        part = mpartial(vals, kn, n)
        x, mask, cond = build_M(self.feat[w], i, n, self.X[w, i], kn, part, self.prev[w, i], i > 0, self.g[w, i], self.gK[w, i], keep, MI[t])
        ok = self.ok[w, i, MI[t]]
        return x[ok], mask[ok], cond[ok], self.c[w, i, MI[t]][ok].long(), self.f[w, i, MI[t]][ok].long(), self.sid[w][ok]

    def ns(self, t):
        return [n for n in (5, 6) if t in self.ord[n]]

    def sample(self, t, m, gen):
        """m random examples of type t: blocks uniform over the 12 (types of 6-segment blocks: the last block)."""
        w = torch.randint(0, self.N, (m,), device=dev, generator=gen)
        i = torch.randint(0, NBLK, (m,), device=dev, generator=gen) if 5 in self.ns(t) else torch.full((m,), NBLK - 1, device=dev)
        keep = (torch.rand(m, device=dev, generator=gen) < .5).float()
        out = []
        for n, s in ((5, i < NBLK - 1), (6, i == NBLK - 1)):
            if s.any() and n in self.ns(t):
                out.append(self.batch(t, n, w[s], i[s], keep[s]))
        return [torch.cat([o[k] for o in out]) for k in range(6)]

    def eval_set(self, t, nmax=4096):
        """fixed examples (w, i) per n."""
        g = torch.Generator(device=dev).manual_seed(0)
        out = []
        for n in self.ns(t):
            ii = torch.arange(NBLK - 1, device=dev) if n == 5 else torch.tensor([NBLK - 1], device=dev)
            tot = self.N * len(ii)
            sel = torch.arange(tot, device=dev) if tot <= nmax else torch.randint(0, tot, (nmax,), device=dev, generator=g)
            out.append((n, torch.div(sel, len(ii), rounding_mode='floor'), ii[sel % len(ii)]))
        return out

    def eval_batches(self, t, keep):
        for n, w, i in self.eval_set(t):
            yield n, self.batch(t, n, w, i, torch.full((len(w),), float(keep), device=dev))


class PoolJ:
    def __init__(self, names, part, bins):
        from b1.b15core import N6 as _n
        st = st_()
        S = []
        sid = []
        for k, nm in enumerate(names):
            for s in load_slim(nm)[part]:
                S.append(s)
                sid.append(k)
        n = max(len(s['m6']) for s in S)
        P = lambda f: T_(np.stack([np.pad(a, [(0, n - len(a))] + [(0, 0)] * (a.ndim - 1)) for a in map(f, S)]))
        tk = [seg_tokens(s) for s in S]
        for s, t in zip(S, tk):
            s['_t'] = t
        self.S = dict(m6=P(lambda s: s['m6']), s6=P(lambda s: s['s6']), k6=P(lambda s: s['k6']), doy=P(lambda s: s['doy']), days=P(lambda s: s['days']),
                      g=P(lambda s: s['_t'][2]), zs6=P(lambda s: (s['s6'] - st.g_mu[0]) / st.g_sd[0]), zsk6=P(lambda s: (s['sk6'] - st.g_mu[1]) / st.g_sd[1]))
        self.tau = P(lambda s: s['_t'][0])
        cs = lambda x: np.r_[0, np.cumsum(x)]
        self.cc = T_(np.stack([np.pad(cs(s['calm']), (0, n - len(s['m6'])), mode='edge') for s in S]), torch.float64)
        self.hh = T_(np.stack([np.pad(cs(s['hrs']), (0, n - len(s['m6'])), mode='edge') for s in S]), torch.float64)
        self.n6 = T_([len(s['m6']) for s in S], torch.long)
        self.sid = T_(sid, torch.long)
        bb, jj = np.concatenate([np.full(len(s['m6']), k) for k, s in enumerate(S)]), np.concatenate([np.arange(len(s['m6'])) for s in S])
        self.b, self.j = T_(bb, torch.long), T_(jj, torch.long)
        tau = np.concatenate([s['_t'][0] for s in S])
        sg = np.concatenate([s['_t'][1] for s in S])
        self.c, self.f = {}, {}
        for k in range(4):
            c, f = coarse_fine(bins['J'][f'T{k + 1}'], tau[:, k])
            self.c[f'T{k + 1}'], self.f[f'T{k + 1}'] = T_(c, torch.long), T_(f, torch.long)
        self.c['S5'], self.f['S5'] = T_(sg > 0, torch.long), torch.full((len(bb),), -100, device=dev)
        self.types, self.N = JT, len(bb)
        for s in S:
            del s['_t']

    def batch(self, t, r, keep, gen, drop=None):
        """calm of the segment's month block: the block start is random (5 segments, or 6 with probability 1 / 12)."""
        b, j = self.b[r], self.j[r]
        Q = len(r)
        L = torch.where(torch.rand(Q, device=dev, generator=gen) < 1 / 12, 6, 5)
        o = (torch.rand(Q, device=dev, generator=gen) * L).long()
        a = torch.minimum((j - o).clamp(min=0), self.n6[b] - L)
        C = (self.cc[b, a + L] - self.cc[b, a]) / (4 * (self.hh[b, a + L] - self.hh[b, a])).clamp_min(1)
        pos = torch.stack([(j - a).float() / 5, (L == 6).float()], -1)
        k = JT.index(t)
        x, mask, cond = build_J(self.S, b, j, self.n6[b], self.tau[b, j], k, C.float(), keep, pos, drop)
        return x, mask, cond, self.c[t][r], self.f[t][r], self.sid[b]

    def sample(self, t, m, gen):
        r = torch.randint(0, self.N, (m,), device=dev, generator=gen)
        keep = (torch.rand(m, device=dev, generator=gen) < .5).float()
        return self.batch(t, r, keep, gen, (torch.rand(m, device=dev, generator=gen) < .1).float())

    def eval_batches(self, t, keep, nmax=16384):
        g = torch.Generator(device=dev).manual_seed(0)
        r = torch.arange(self.N, device=dev) if self.N <= nmax else torch.randint(0, self.N, (nmax,), device=dev, generator=g)
        for a in range(0, len(r), 8192):
            rr = r[a:a + 8192]
            yield 0, self.batch(t, rr, torch.full((len(rr),), float(keep), device=dev), g)


TYPEID = {'M': MI, 'J': {t: i for i, t in enumerate(JT)}}


def ce(lc, lf, c, f):
    a = F.cross_entropy(lc, c)
    m = f >= 0
    return a + (F.cross_entropy(lf[m], f[m]) if m.any() else 0.)


@torch.no_grad()
def evaluate(net, P, kind, site=None):
    """-> {type: [CE without calm, CE with calm]}, and per (type, n) for TopM."""
    net.eval()
    R, Rn = {}, {}
    for t in P.types:
        r = []
        for keep in (0, 1):
            s = m = 0.
            for n, (x, mk, cd, c, f, sid) in P.eval_batches(t, keep):
                if not len(c):
                    continue
                sd = sid if site is None else torch.full_like(sid, site)
                e = float(ce(*net(x, mk, cd, torch.full_like(c, TYPEID[kind][t]), c, sd), c, f))
                s, m = s + e * len(c), m + len(c)
                Rn[f'{t}|{n}|{keep}'] = e
            r.append(s / max(m, 1))
        R[t] = r
    net.train()
    return R, Rn


def score(R):
    return float(np.mean([v for r in R.values() for v in r]))


def block_nll(Rn):
    """nats per block (TopM): sum over the block's tokens, 5- and 6-segment blocks, without / with calm, wind and solar."""
    o = {}
    for n in (5, 6):
        for k in (0, 1):
            for nm, sel in (('wind', False), ('solar', True)):
                o[f'n{n}_calm{k}_{nm}'] = float(sum(Rn.get(f'{t}|{n}|{k}', 0.) for t in mtypes(n) if t.startswith('K') == sel))
    return o


def fit(net, kind, Ptr, Pho, lr, seed, cfg, path, tag, site=None):
    """resumable: {path}_state.pt after every 10 checks."""
    sf, df = f'{path}_state.pt', f'{path}_done.json'
    if os.path.exists(df):
        return json.load(open(df))
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    gen = torch.Generator(device=dev).manual_seed(seed + 1)
    rng = np.random.default_rng(seed + 1)
    t0, log, step, acc = time.time(), [], 0, []
    if os.path.exists(sf):
        s = torch.load(sf, map_location=dev, weights_only=False)
        net.load_state_dict(s['net']), opt.load_state_dict(s['opt']), gen.set_state(s['gen'].cpu())
        rng.bit_generator.state = s['rng']
        log, step, best, bstep, t0 = s['log'], s['step'], s['best'], s['bstep'], time.time() - s['sec']
        torch.set_rng_state(s['trng'].cpu())
    else:
        best, bstep = score(evaluate(net, Pho, kind, site)[0]), 0
        log.append(dict(step=0, hold=best))
        save_net(net, f'{path}.pt', step=0)
    net.train()
    while step < cfg['maxstep'] and step - bstep < cfg['patience']:
        step += 1
        loss = 0
        for k in rng.integers(0, len(Ptr.types), NCAT):
            t = Ptr.types[k]
            x, mk, cd, c, f, sid = Ptr.sample(t, PER, gen)
            sd = sid if site is None else torch.full_like(sid, site)
            loss = loss + ce(*net(x, mk, cd, torch.full_like(c, TYPEID[kind][t]), c, sd), c, f) / NCAT
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        acc.append(loss.detach())
        if step % cfg['every'] == 0 or step == cfg['maxstep']:
            h = score(evaluate(net, Pho, kind, site)[0])
            log.append(dict(step=step, sec=time.time() - t0, train=float(torch.stack(acc).mean()), hold=h))
            acc = []
            if h < best:
                best, bstep = h, step
                save_net(net, f'{path}.pt', step=step)
            if step % (10 * cfg['every']) == 0 or step == cfg['every']:
                print(tag, 'step', step, f'{time.time() - t0:.0f}s', 'train', round(log[-1]['train'], 4), 'hold', round(h, 4), 'best', round(best, 4),
                      '@', bstep, flush=True)
                tmp = f'{sf}.{os.getpid()}'
                torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), gen=gen.get_state(), rng=rng.bit_generator.state, log=log, step=step,
                                best=best, bstep=bstep, sec=time.time() - t0, trng=torch.get_rng_state()), tmp)
                os.replace(tmp, sf)
    R = dict(best=best, step=bstep, steps=step, log=log, sec=time.time() - t0, lr=lr)
    jdump(R, df)
    if os.path.exists(sf):
        os.remove(sf)
    return R


def top(kind, base, seed):
    from b1.b12_sites import GROUPS
    os.makedirs(MDIR, exist_ok=True)
    name = f'{kind}_{base}_s{seed}'
    if os.path.exists(f'{MDIR}/{name}.json'):
        print(name, 'already done', flush=True)
        return
    t0 = time.time()
    bins = load_bins()
    Pool = PoolM if kind == 'M' else PoolJ
    R = dict(name=name)
    Kho = Pool([KASSO], 'ho', bins)
    if base == 'K':
        torch.manual_seed(seed)
        net = SiteTop(kind, 1).to(dev)
        R['params'] = sum(p.numel() for p in net.parameters())
        Ktr = Pool([KASSO], 'tr', bins)
        r = fit(net, kind, Ktr, Kho, K_LR, seed, FT, f'{MDIR}/{name}', name)
        R.update(step=r['step'], lr=K_LR, log=r['log'], train_sec=r['sec'])
        site = 0
    else:
        sites = GROUPS['ALL'] if not SMOKE else GROUPS['ALL'][:2]
        pre = f'{MDIR}/{kind}_pre_s{seed}'
        torch.manual_seed(seed)
        net = SiteTop(kind, len(sites)).to(dev)
        if not os.path.exists(f'{pre}_done.json'):
            Ptr, Pho = Pool(sites, 'tr', bins), Pool(sites, 'ho', bins)
            print(name, 'sites', len(sites), 'train rows', Ptr.N, 'load', f'{time.time() - t0:.0f}s', flush=True)
            fit(net, kind, Ptr, Pho, PRE['lr'], seed, PRE, pre, f'{name}/pre')
            del Ptr, Pho
            torch.cuda.empty_cache()
        r = json.load(open(f'{pre}_done.json'))
        R['pre'] = dict(best=r['best'], step=r['step'], steps=r['steps'], sec=r['sec'], sites=len(sites))
        Ktr = Pool([KASSO], 'tr', bins)
        zs = add_kasso(load_net(f'{pre}.pt', dev))
        site = zs.default_site
        R['zs_hold'] = score(evaluate(zs, Kho, kind, site)[0])
        G = {}
        for lr in FT_LR:
            net = add_kasso(load_net(f'{pre}.pt', dev))
            G[lr] = fit(net, kind, Ktr, Kho, lr, seed, FT, f'{MDIR}/{name}_lr{lr:g}', f'{name}/ft{lr:g}', site)
        lr = min(G, key=lambda k: G[k]['best'])
        torch.save(torch.load(f'{MDIR}/{name}_lr{lr:g}.pt', map_location='cpu', weights_only=False), f'{MDIR}/{name}.pt')
        R.update(lr=lr, step=G[lr]['step'], log=G[lr]['log'], grid={f'{k:g}': dict(best=v['best'], step=v['step'], sec=v['sec']) for k, v in G.items()})
    net = load_net(f'{MDIR}/{name}.pt', dev)
    for nm, P in (('hold', Kho), ('train', Ktr)):
        E, En = evaluate(net, P, kind, site)
        R[nm] = dict(score=score(E), no_calm=float(np.mean([v[0] for v in E.values()])), calm=float(np.mean([v[1] for v in E.values()])), types=E)
        if kind == 'M':
            R[nm]['nll_block'] = block_nll(En)
    R['sec'] = time.time() - t0
    jdump(R, f'{MDIR}/{name}.json')
    print(name, 'done', f'{R["sec"]:.0f}s', 'step', R['step'], 'lr', R['lr'], 'hold', round(R['hold']['score'], 4), 'zs', R.get('zs_hold'), flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'data':
        for nm in a[1:]:
            make_data(nm)
    elif a[0] == 'bins':
        make_bins()
    elif a[0] == 'top':
        top(a[1], a[2], int(a[3]))
    elif a[0] == 'nb':
        from b1.b15_state import train_nb
        train_nb(int(a[1]))
