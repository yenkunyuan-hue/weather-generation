"""B12 TopNet with a site token: multisite pretraining and Kasso fine-tuning (sections 4.1-4.6).

Fixed for every column: Kasso token bins (bins3), Kasso input normalisation (st), TopNet structure / optimiser /
batch (8 x 256 tokens, token drop 0.1, AdamW wd 0.01, grad clip 1).
Site token: one learnable vector per site (nn.Embedding), added to the conditioning vector at the same place as the
doy embedding: c = silu(cin(doy) + e_type(type) + e_site(site)). No coordinates or site statistics are input.
Kasso token: created at fine-tune time, initial value = mean of the pretraining site tokens.
Sizes: base = TopNet (d 64, 2 blocks); L = d 128, 2 blocks (about 4x the parameters).

python -m b1.b12_train pre  COL SIZE SEED     pretrain on the sites of COL (2005-18), early stop on their 2019-20 CE
python -m b1.b12_train K    SIZE SEED [n3]    Kasso only from scratch (14 years, or the B11 n=3 group 1 years)
python -m b1.b12_train ft   COL SIZE SEED MODE   MODE ft | fz | ft3 (+ the zs reading), from pre_COL_SIZE_sSEED
-> b1/out/b12/m_*.pt / .json
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from b1.b3core import FEATT, ROLEST, TI_TOP, TOPT as TOPT_ALL, Net3, TState3, build_top
from b1.b11_train import TYPES, NCAT, PER, index, year_groups, score
from b1.b12_sites import GROUPS, load_site
from b1.b4_prep import load
from b1.core import TState, nparams
from b1.prep import OUT

dev = os.environ.get('B1_DEV', 'cuda')
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', os.environ.get('SLURM_CPUS_PER_TASK', 8))))
ODIR = f'{OUT}/b12'
SIZES = {'base': dict(d=64, heads=4, nblk=2, p=0.2), 'L': dict(d=128, heads=4, nblk=2, p=0.2)}
FT_LR = {'ft': (1e-4, 3e-5), 'ft3': (1e-4, 3e-5), 'fz': (1e-3, 3e-4)}
K_LR = 3e-4
# pretraining sees up to 52x the data: longer budget, evaluation every 250 steps
PRE = dict(maxstep=int(os.environ.get('B12_PRE_MAX', 40000)), every=250, patience=2500, lr=3e-4)
FT = dict(maxstep=6000, every=100, patience=1500)
if os.environ.get('B12_SMOKE'):
    ODIR = f'{OUT}/b12_smk'
    PRE.update(maxstep=60, every=20, patience=40)
    FT.update(maxstep=40, every=20, patience=40)


class SiteNet(Net3):
    def __init__(self, nsite, d, heads, nblk, p):
        super().__init__(FEATT, ROLEST, len(TOPT_ALL), 4, d=d, heads=heads, nblk=nblk, p=p)
        self.e_site = nn.Embedding(nsite, d)
        self.default_site = nsite - 1
        self.cfg = dict(nsite=nsite, d=d, heads=heads, nblk=nblk, p=p)

    def trunk(self, x, role, mask, cond, typ, site=None):
        if site is None:
            site = torch.full((len(x),), self.default_site, device=x.device, dtype=torch.long)
        h = self.inp(x) + self.role(role)[None]
        c = F.silu(self.cin(cond) + self.e_type(typ) + self.e_site(site))
        for blk in self.blocks:
            h = blk(h, c, mask)
        return self.ln(h[:, 0])

    def forward(self, x, role, mask, cond, typ, cbin, site=None):
        hq = self.trunk(x, role, mask, cond, typ, site)
        return self.head_c(hq), self.fine(hq, cbin.clamp_min(0))


def make_net(size, nsite):
    return SiteNet(nsite, **SIZES[size]).to(dev)


def save(net, path, **extra):
    torch.save(dict(net=net.state_dict(), cfg=net.cfg, **extra), path)


def load_model(name):
    ck = torch.load(f'{ODIR}/m_{name}.pt', map_location=dev)
    c = ck['cfg']
    net = SiteNet(c['nsite'], c['d'], c['heads'], c['nblk'], c['p']).to(dev)
    net.load_state_dict(ck['net'])
    return net.eval()


def add_kasso_token(net):
    """new embedding with one more row (Kasso) = mean of the existing site tokens."""
    old = net.e_site.weight.data
    e = nn.Embedding(old.shape[0] + 1, old.shape[1]).to(old.device)
    e.weight.data[:-1] = old
    e.weight.data[-1] = old.mean(0)
    net.e_site = e
    net.cfg = dict(net.cfg, nsite=old.shape[0] + 1)
    net.default_site = old.shape[0]
    return net


# ---------------------------------------------------------------- data
class Pool:
    """several sites: one TState over all their sequences, token index with the site id of every token."""

    def __init__(self, seq_lists, st, bins, years=None):
        seqs, sid = [], []
        for k, sl in enumerate(seq_lists):
            seqs += sl
            sid += [k] * len(sl)
        self.ts = TState3(TState(seqs, st, dev), seqs, dev)
        self.ts.calm_on = False
        self.idx = index(seqs, bins, years)
        self.sid = torch.tensor(sid, device=dev)
        self.nsite = len(seq_lists)
        self.seq_site = sid


def ce_batch(net, ts, typ, b, i, c, f, site, drop=None):
    x, role, m, cond = build_top(ts, typ, b, i, drop)
    tt = torch.full((len(c),), TI_TOP[typ], device=dev)
    lc, lf = net(x, role, m, cond, tt, c, site)
    a = F.cross_entropy(lc, c, reduction='sum')
    mk = f >= 0
    bf = F.cross_entropy(lf[mk], f[mk], reduction='sum') if mk.any() else torch.zeros((), device=dev)
    return a, bf, len(c), int(mk.sum())


@torch.no_grad()
def evaluate(net, P, site_map=None, per_site=False):
    """CE per type (coarse + fine), score = mean over types. site_map: pool site k -> model site id (default: k)."""
    net.eval()
    sm = torch.arange(P.nsite, device=dev) if site_map is None else torch.as_tensor(site_map, device=dev)
    acc = {}
    for t in TYPES:
        b, i, c, f = P.idx[t]
        for s in range(0, len(b), 8192):
            bb = b[s:s + 8192]
            sk = P.sid[bb]
            x, role, m, cond = build_top(P.ts, t, bb, i[s:s + 8192])
            tt = torch.full((len(bb),), TI_TOP[t], device=dev)
            cc, ff = c[s:s + 8192], f[s:s + 8192]
            lc, lf = net(x, role, m, cond, tt, cc, sm[sk])
            la = F.cross_entropy(lc, cc, reduction='none')
            mk = ff >= 0
            lb = torch.zeros_like(la)
            if mk.any():
                lb[mk] = F.cross_entropy(lf[mk], ff[mk], reduction='none')
            for k in (range(P.nsite) if per_site else [None]):
                sel = torch.ones_like(sk, dtype=torch.bool) if k is None else sk == k
                key = (t, k)
                A, Bf, n, nf = acc.get(key, (0., 0., 0, 0))
                acc[key] = (A + float(la[sel].sum()), Bf + float(lb[sel & mk].sum()), n + int(sel.sum()), nf + int((sel & mk).sum()))
    net.train()
    out = {}
    for k in (range(P.nsite) if per_site else [None]):
        r = {t: (acc[(t, k)][0] / max(acc[(t, k)][2], 1), (acc[(t, k)][1] / acc[(t, k)][3]) if acc[(t, k)][3] else None,
                 acc[(t, k)][2]) for t in TYPES}
        out[k] = r
    return out if per_site else out[None]


def set_trainable(net, mode):
    for nm, p in net.named_parameters():
        p.requires_grad = mode != 'fz' or nm.startswith(('head_c', 'head_f', 'e_c', 'e_site'))


def fit(net, Ptr, Pho, lr, seed, tag, path, cfg, site_map_tr=None, site_map_ho=None, mask_site_grad=None):
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    gen = torch.Generator(device=dev).manual_seed(seed + 1)
    rng = np.random.default_rng(seed + 1)
    smtr = torch.arange(Ptr.nsite, device=dev) if site_map_tr is None else torch.as_tensor(site_map_tr, device=dev)
    log, t0 = [], time.time()
    best = score(evaluate(net, Pho, site_map_ho))
    bstep = 0
    log.append(dict(step=0, hold=best))
    save(net, path, step=0)
    for step in range(1, cfg['maxstep'] + 1):
        cats = [TYPES[k] for k in rng.integers(0, len(TYPES), NCAT)]
        loss = 0
        for t in cats:
            b, i, c, f = Ptr.idx[t]
            sel = torch.randint(0, len(b), (PER,), device=dev, generator=gen)
            drop = (torch.rand(PER, 2, device=dev, generator=gen) < 0.1).float()
            a, bf, k, kf = ce_batch(net, Ptr.ts, t, b[sel], i[sel], c[sel], f[sel], smtr[Ptr.sid[b[sel]]], drop)
            loss = loss + (a / k + (bf / max(kf, 1))) / len(cats)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % cfg['every'] == 0:
            hm = score(evaluate(net, Pho, site_map_ho))
            log.append(dict(step=step, sec=time.time() - t0, loss=float(loss.detach()), hold=hm))
            if hm < best:
                best, bstep = hm, step
                save(net, path, step=step)
            if step % (cfg['every'] * 10) == 0:
                print(tag, 'lr', lr, 'step', step, f'{time.time() - t0:.0f}s', 'loss', round(float(loss), 4), 'hold', round(hm, 4),
                      'best', round(best, 4), '@', bstep, flush=True)
            if step - bstep >= cfg['patience']:
                break
    return best, bstep, log, time.time() - t0


_K = {}


def kasso():
    if not _K:
        d = load()
        _K.update(d=d, st=d['st'], bins=d['bins3'])
        _K['ho'] = Pool([d['ho']], d['st'], d['bins3'])
        evs = [d['ev'][Y] for Y in sorted(d['ev'])]
        _K['ev'] = Pool([evs], d['st'], d['bins3'])
    return _K


def kasso_train(years=None):
    K = kasso()
    return Pool([K['d']['tr']], K['st'], K['bins'], years)


def kasso_readout(net, years=None):
    """Kasso CE (default site = Kasso) on holdout / eval / train years (in-sample)."""
    K = kasso()
    R = dict(hold=evaluate(net, K['ho'], [net.default_site]), eval=evaluate(net, K['ev'], [net.default_site]),
             insample=evaluate(net, kasso_train(years), [net.default_site]))
    for k in ('hold', 'eval', 'insample'):
        R[f'{k}_score'] = score(R[k])
    return R


def main_pre(col, size, seed):
    os.makedirs(ODIR, exist_ok=True)
    t0 = time.time()
    K = kasso()
    sites = GROUPS[col]
    S = [load_site(nm) for nm in sites]
    Ptr = Pool([s['tr'] for s in S], K['st'], K['bins'])
    Pho = Pool([s['ho'] for s in S], K['st'], K['bins'])
    tl = time.time() - t0
    torch.manual_seed(seed)
    net = make_net(size, len(sites))
    name = f'pre_{col}_{size}_s{seed}'
    path = f'{ODIR}/m_{name}.pt'
    print(name, 'sites', len(sites), 'params', nparams(net), 'train tokens', {t: len(v[0]) for t, v in Ptr.idx.items()},
          'load', f'{tl:.0f}s', flush=True)
    best, bstep, log, sec = fit(net, Ptr, Pho, PRE['lr'], seed, name, path, PRE)
    net = load_model(name)
    per = evaluate(net, Pho, per_site=True)
    R = dict(name=name, col=col, size=size, seed=seed, sites=sites, params=nparams(net), best_step=bstep, best=best,
             hold_sites={sites[k]: score(v) for k, v in per.items()}, log=log, train_sec=sec, sec=time.time() - t0)
    # zero-shot on Kasso: Kasso token = mean of the site tokens
    zs = add_kasso_token(load_model(name))
    R['zs'] = kasso_readout(zs)
    json.dump(R, open(f'{ODIR}/m_{name}.json', 'w'), indent=1, default=float)
    print(name, 'done', f'{time.time() - t0:.0f}s', 'best', round(best, 4), '@', bstep, 'zs Kasso hold', round(R['zs']['hold_score'], 4),
          flush=True)


def main_K(size, seed, n3):
    os.makedirs(ODIR, exist_ok=True)
    t0 = time.time()
    K = kasso()
    years = year_groups()[3][0] if n3 else None
    Ptr = kasso_train(years)
    torch.manual_seed(seed)
    net = make_net(size, 1)
    name = f'K{"3" if n3 else ""}_{size}_s{seed}'
    path = f'{ODIR}/m_{name}.pt'
    best, bstep, log, sec = fit(net, Ptr, K['ho'], K_LR, seed, name, path, FT)
    net = load_model(name)
    R = dict(name=name, size=size, seed=seed, years=years, params=nparams(net), best_step=bstep, log=log, train_sec=sec,
             **kasso_readout(net, years), sec=time.time() - t0)
    json.dump(R, open(f'{ODIR}/m_{name}.json', 'w'), indent=1, default=float)
    print(name, 'done', f'{time.time() - t0:.0f}s', 'best step', bstep, 'hold', round(R['hold_score'], 4), 'eval',
          round(R['eval_score'], 4), flush=True)


def main_ft(col, size, seed, mode):
    t0 = time.time()
    K = kasso()
    years = year_groups()[3][0] if mode == 'ft3' else None
    Ptr = kasso_train(years)
    src = f'pre_{col}_{size}_s{seed}'
    name = f'{mode}_{col}_{size}_s{seed}'
    grid = {}
    for lr in FT_LR[mode]:
        net = add_kasso_token(load_model(src)).train()
        set_trainable(net, mode)
        p = f'{ODIR}/m_{name}_lr{lr:g}.pt'
        kid = net.default_site
        b_, s_, l_, sec = fit(net, Ptr, K['ho'], lr, seed, name, p, FT, site_map_tr=[kid], site_map_ho=[kid])
        grid[lr] = dict(best=b_, step=s_, log=l_, sec=sec)
    lr_sel = min(grid, key=lambda k: grid[k]['best'])
    os.replace(f'{ODIR}/m_{name}_lr{lr_sel:g}.pt', f'{ODIR}/m_{name}.pt')
    for lr in grid:
        if lr != lr_sel and os.path.exists(f'{ODIR}/m_{name}_lr{lr:g}.pt'):
            os.remove(f'{ODIR}/m_{name}_lr{lr:g}.pt')
    net = load_model(name)
    R = dict(name=name, src=src, mode=mode, years=years, lr=lr_sel, best_step=grid[lr_sel]['step'],
             lr_grid={str(k): dict(best=v['best'], step=v['step'], sec=v['sec']) for k, v in grid.items()},
             log=grid[lr_sel]['log'], **kasso_readout(net, years), sec=time.time() - t0)
    json.dump(R, open(f'{ODIR}/m_{name}.json', 'w'), indent=1, default=float)
    print(name, 'done', f'{time.time() - t0:.0f}s', 'lr', lr_sel, 'step', R['best_step'], 'hold', round(R['hold_score'], 4),
          'eval', round(R['eval_score'], 4), flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'pre':
        main_pre(a[1], a[2], int(a[3]))
    elif a[0] == 'K':
        main_K(a[1], int(a[2]), len(a) > 3 and a[3] == 'n3')
    elif a[0] == 'ft':
        main_ft(a[1], a[2], int(a[3]), a[4])
    elif a[0] == 'chain':      # pre then the three readings, in one process
        col, size, seed = a[1], a[2], int(a[3])
        if not os.path.exists(f'{ODIR}/m_pre_{col}_{size}_s{seed}.json'):
            main_pre(col, size, seed)
        for mode in ('ft', 'fz', 'ft3'):
            if not os.path.exists(f'{ODIR}/m_{mode}_{col}_{size}_s{seed}.json'):
                main_ft(col, size, seed, mode)
