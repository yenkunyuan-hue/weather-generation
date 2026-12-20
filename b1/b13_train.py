"""B13 training: the trainable modules below the daily mean, Kasso only (K) or multisite pretraining + Kasso fine-tune.

Modules (section 1.1)
  low   one AR6 network (Net3) for all lower token types W3 / W4 / W5 (-t: state shares as input, b9_low), K1..K5 (solar k),
        A6; checkpoints per group W3 / W4 / W5 / A6 / K by holdout CE (as b6_train / b9_low)
  df    DF3-m (2 channels: wind d, clearness dk; A6 in stem and AdaLN path)
  pv    p_V without d (state chain MLP, b9_state 'V' nod)
  pc    p_V2 per-day count MLP (b10_pv2)
  M (diurnal base, defines the W tokens), bins, normalisers, v_min / DM: Kasso's, fixed, never retrained.
Site token: one learnable vector per site per module, added where doy enters the conditioning
  (low: c = silu(cin(cond) + e_type + e_site); df: c = silu(t_emb + cemb(doy, hour, A6) + e_site); pv / pc: added to the first
  hidden layer's pre-activation). The Kasso token is created at fine-tune time = mean of the pretraining tokens (zs uses it as is);
  in the +K columns Kasso is one of the pretraining sites with its own token.
Stages
  K     Kasso only, from scratch, the original budgets (low 3300 steps, df 4000 steps, pv 60 epochs, pc 150 epochs)
  pre   sites of the column (2005-2018, equal weight), early stop on the sites' own 2019-2020 loss
        (+K columns: early stop on the Kasso holdout; the checkpoint by the other sites' holdout is kept too)
  ft    full fine-tune on Kasso 2005-2018 from pre (lr grid, steps chosen on the Kasso holdout 2019-2020; step 0 included)
  zs    pre + mean token (+K: mix = pre with the Kasso token), no training
python -m b1.b13_train run COL SEED MODS     MODS = comma list of low, df, pv, pc  (does pre / K, then ft, zs readouts)
"""
import copy
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from b1.prep import OUT

dev = 'cuda'
SMOKE = bool(os.environ.get('B13_SMOKE'))
ODIR = f'{OUT}/b13/smk' if SMOKE else f'{OUT}/b13/m'
KASSO = 'Kasso'

SITES_ALL = None


def groups():
    from b1.b12_sites import GROUPS
    return GROUPS


COLS = {
    'K': dict(sites=[], size='base'),
    'S8': dict(sites='S8', size='base'),
    'C8': dict(sites='C8', size='base'),
    'ALL': dict(sites='ALL', size='base', pre_max=80000),      # pretraining cap 40000 -> 80000 (user 2026-12-15)
    'ALL40': dict(sites='ALL', size='base'),                   # snapshot of ALL at the 40000-step cap (evaluation only)
    'ALL-L': dict(sites='ALL', size='L', pre_max=80000),
    'ALL+K': dict(sites='ALL', size='base', withK=True, pre_max=80000),
    'ALL-L+K': dict(sites='ALL', size='L', withK=True, pre_max=80000),
    # B13 supplement 1 (2026-12-15): ALL-L's structure, Kasso only from scratch; cap 80000 and patience as ALL-L's pretraining.
    # p_V / p_V2 have no L size (same as ALL-L): K-L uses K's (user 2026-12-15).
    'K-L': dict(sites=[], size='L', konly=True, max=80000),
    # B13 supplement 2 (2026-12-15): shrink-and-perturb of ALL40's pretrained weights, then fine-tune on Kasso
    'ALL40-SP3': dict(sites='ALL', size='base', sp=0.3, src='ALL40'),
    'ALL40-SP6': dict(sites='ALL', size='base', sp=0.6, src='ALL40'),
}
SIZE = {'low': {'base': dict(d=96, heads=4, nblk=3, p=0.1), 'L': dict(d=192, heads=4, nblk=3, p=0.1)},
        'df': {'base': dict(d=96, nblk=6), 'L': dict(d=192, nblk=6)}}
BUDGET = dict(
    K=dict(low=dict(max=3300, every=500, pat=10 ** 9), df=dict(max=4000, every=500, pat=10 ** 9), pv=dict(ep=60), pc=dict(ep=150)),
    pre=dict(low=dict(max=40000, every=500, pat=5000), df=dict(max=40000, every=500, pat=5000), pv=dict(ep=60, pat=8), pc=dict(ep=40, pat=8)),
    ft=dict(low=dict(max=3000, every=250, pat=1000, lrs=(1e-4, 3e-5)), df=dict(max=3000, every=250, pat=1000, lrs=(5e-5, 2e-5)),
            pv=dict(ep=30, lrs=(1e-3, 3e-4)), pc=dict(ep=60, lrs=(1e-3, 3e-4))),
)
LR = dict(low=3e-4, df=2e-4, pv=3e-3, pc=3e-3)
if SMOKE:
    for st_ in BUDGET.values():
        for m_, b_ in st_.items():
            if 'max' in b_:
                b_.update(max=20, every=10, pat=10 ** 9)
            if 'ep' in b_:
                b_['ep'] = 2


def col_sites(col):
    c = COLS[col]
    s = c['sites']
    s = [] if not s else sorted(set(groups()[s]))
    if SMOKE:
        s = s[:2]
    if c.get('withK'):
        s = s + [KASSO]
    return s


def jdump(o, f):
    os.makedirs(os.path.dirname(f), exist_ok=True)
    tmp = f'{f}.{os.getpid()}'
    json.dump(o, open(tmp, 'w'), indent=1, default=float)
    os.replace(tmp, f)


def tag(col, mod, stage, seed, extra=''):
    return f'{ODIR}/{col}_{mod}_{stage}_s{seed}{extra}'


# ============================================================ resume (12 h job limit: re-running a job continues)
class Resume:
    """{ftag}_state.pt after every check (nets, optimiser, RNGs, log, best); {ftag}_done.json when finished."""

    def __init__(self, ftag):
        self.f, self.d = f'{ftag}_state.pt', f'{ftag}_done.json'

    def finished(self):
        return json.load(open(self.d)) if os.path.exists(self.d) else None

    def load(self):
        return torch.load(self.f, map_location=dev, weights_only=False) if os.path.exists(self.f) else None

    def save(self, **st):
        st['torch_rng'], st['cuda_rng'] = torch.get_rng_state(), torch.cuda.get_rng_state()
        tmp = f'{self.f}.{os.getpid()}'
        torch.save(st, tmp)
        os.replace(tmp, self.f)

    def finish(self, res):
        jdump(res, self.d)
        if os.path.exists(self.f):
            os.remove(self.f)


def _rng_restore(st):
    torch.set_rng_state(st['torch_rng'].cpu())
    torch.cuda.set_rng_state(st['cuda_rng'].cpu())


# ============================================================ site-token networks
from b1.b3core import FEAT3, ROLES3, LOWT, Net3            # noqa: E402
from b1.b6core import NCOND6                              # noqa: E402


class SiteLow(Net3):
    def __init__(self, nsite, d=96, heads=4, nblk=3, p=0.1):
        super().__init__(FEAT3, ROLES3, len(LOWT), NCOND6, d=d, heads=heads, nblk=nblk, p=p)
        self.e_site = nn.Embedding(max(nsite, 1), d)
        nn.init.zeros_(self.e_site.weight)
        self.register_buffer('site0', torch.zeros((), dtype=torch.long))
        self.site = None                                   # per-row site ids (training); None -> site0

    def trunk(self, x, role, mask, cond, typ):
        s = self.site if self.site is not None else self.site0.expand(x.shape[0])
        h = self.inp(x) + self.role(role)[None]
        c = F.silu(self.cin(cond) + self.e_type(typ) + self.e_site(s))
        for blk in self.blocks:
            h = blk(h, c, mask)
        return self.ln(h[:, 0])


from b1.df import DF, NCOND                                 # noqa: E402


class SiteDF(DF):
    """DF3-m (DF2 stem with the A6 channel, cemb on [doy, hour, A6]) + site token in the AdaLN path."""

    def __init__(self, nsite, d=96, nblk=6):
        super().__init__(d=d, nblk=nblk)
        self.stem = nn.Conv1d(2 + NCOND + 1, d, 3, padding=1)
        self.cemb = nn.Linear(9, d)
        self.e_site = nn.Embedding(max(nsite, 1), d)
        nn.init.zeros_(self.e_site.weight)
        self.register_buffer('site0', torch.zeros((), dtype=torch.long))
        self.site = None

    def forward(self, x, t, cond):
        s = self.site if self.site is not None else self.site0.expand(x.shape[0])
        fr = torch.exp(-math.log(10000) * torch.arange(32, device=x.device) / 32)
        te = self.temb(torch.cat([torch.sin(1000 * t[:, None] * fr), torch.cos(1000 * t[:, None] * fr)], -1))
        cm = torch.cat([cond[:, 16:24], cond[:, NCOND:NCOND + 1]], 1)
        c = F.silu(te[:, None] + self.cemb(cm.transpose(1, 2)) + self.e_site(s)[:, None])
        h = self.stem(torch.cat([x, cond], 1)).transpose(1, 2)
        for blk in self.blocks:
            h = blk(h, c)
        return self.out(h).transpose(1, 2)


class SiteMLP(nn.Module):
    """Linear(p, h) - SiLU - Linear(h, h) - SiLU - Linear(h, out), site token added to the first pre-activation."""

    def __init__(self, p, out, nsite, h=64):
        super().__init__()
        self.l1, self.l2, self.l3 = nn.Linear(p, h), nn.Linear(h, h), nn.Linear(h, out)
        self.e_site = nn.Embedding(max(nsite, 1), h)
        nn.init.zeros_(self.e_site.weight)
        self.register_buffer('site0', torch.zeros((), dtype=torch.long))
        self.site = None

    def forward(self, z):
        s = self.site if self.site is not None else self.site0.expand(z.shape[0])
        return self.l3(F.silu(self.l2(F.silu(self.l1(z) + self.e_site(s)))))


def add_token(net):
    """new last row = mean of the existing rows; site0 -> it. Returns the new index."""
    W = net.e_site.weight.data
    e = nn.Embedding(W.shape[0] + 1, W.shape[1]).to(W.device)
    e.weight.data[:-1] = W
    e.weight.data[-1] = W.mean(0)
    net.e_site = e
    net.site0.fill_(W.shape[0])
    return W.shape[0]


def make_net(mod, nsite, size, p=None):
    if mod == 'low':
        return SiteLow(nsite, **SIZE['low'][size])
    if mod == 'df':
        return SiteDF(nsite, **SIZE['df'][size])
    return SiteMLP(p, 1 if mod == 'pv' else 9, nsite)


def save(net, f, **extra):
    torch.save(dict(net=net.state_dict(), nsite=net.e_site.weight.shape[0], site0=int(net.site0), **extra), f)


def load_net(mod, f, size='base', p=None):
    ck = torch.load(f, map_location=dev, weights_only=False)
    net = make_net(mod, ck['nsite'], size, ck.get('p', p)).to(dev)
    net.load_state_dict(ck['net'])
    net.site0.fill_(ck['site0'])
    return net, ck


# ============================================================ data
_KREF = {}


def kref():
    if not _KREF:
        from b1.b13_data import kasso_ref
        from b1.b6core import load_m, site_stats
        d = kasso_ref()
        _KREF.update(d=d, m=load_m(dev), sst=site_stats())
    return _KREF


def site_data(name):
    from b1.b13_data import load_site
    return load_site(name)


# ---------------------------------------------------------------- low
class LowData:
    """concatenated sequences of several sites (6 phases each), real states, token index; site id per row."""

    def __init__(self, names, sids, part):
        from b1.b3_train import cat_index, state
        from b1.b6core import LOW_TYPES
        from b1.b9_low import set_c3
        K = kref()
        seqs, srow = [], []
        for nm, si in zip(names, sids):
            s = site_data(nm)[part]
            seqs += s
            srow += [si] * len(s)
        self.ts = set_c3(state(seqs, K['d']['st'], 'B3'))
        self.idx = cat_index(seqs, K['d']['bins6'], LOW_TYPES)
        self.site = torch.tensor(srow, dtype=torch.long, device=dev)
        self.nseq = len(seqs)


def low_ce(net, D, typ, n, gen, train, sel=None):
    from b1.b3_train import ce
    from b1.b3core import LI
    from b1.b9_low import build9
    K = kref()
    b, i, c, f = D.idx[typ]
    if sel is None:
        sel = torch.randint(0, len(b), (n,), device=dev, generator=gen) if train else torch.randperm(len(b), device=dev, generator=gen)[:n]
    b, i, c, f = b[sel], i[sel], c[sel], f[sel]
    drop = (torch.rand(len(b), 3, device=dev, generator=gen) < 0.1).float() if train else None
    x, role, mk, cond = build9(D.ts, typ, b, i, K['m'], K['sst'], drop, K['d']['a6'])
    net.site = D.site[b]
    lc, lf = net(x, role, mk, cond, torch.full((len(b),), LI[typ], device=dev), c)
    net.site = None
    return ce(lc, lf, c, f)


@torch.no_grad()
def low_eval(net, D, n=4096):
    from b1.b6core import GROUPS, LOW_TYPES
    net.eval()
    r = {}
    for typ in LOW_TYPES:
        g = torch.Generator(device=dev).manual_seed(0)
        a, b, nf = low_ce(net, D, typ, n, g, False)
        r[typ] = float(a) + (float(b) if nf else 0.)
    net.train()
    gs = {G: float(np.mean([r[t] for t in v])) for G, v in GROUPS.items()}
    gs['all'] = float(np.mean([r[t] for t in LOW_TYPES]))
    return gs, r


@torch.no_grad()
def low_full(net, D, typ):
    """full-holdout CE of one type (all tokens)."""
    net.eval()
    b = D.idx[typ][0]
    sa, sb, na, nb = 0., 0., 0, 0
    for k in range(0, len(b), 4096):
        sel = torch.arange(k, min(k + 4096, len(b)), device=dev)
        a, bb, nf = low_ce(net, D, typ, 0, None, False, sel)
        sa, na = sa + float(a) * len(sel), na + len(sel)
        sb, nb = sb + float(bb) * nf, nb + nf
    net.train()
    return sa / na + sb / max(nb, 1)


def train_low(net, Dtr, Dho_list, lr, bud, seed, ftag, crit, log_name):
    """AdamW, 8 types x 256 tokens per step (b6_train). Dho_list: {name: LowData}; crit(evals) -> scalar per group dict.
    Saves the best checkpoint per group (W3 / W4 / W5 / A6 / K / all) under ftag_{G}.pt."""
    from b1.b6core import LOW_TYPES
    RS = Resume(ftag)
    fin = RS.finished()
    if fin is not None:
        print(log_name, 'already done', flush=True)
        return fin
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    gen = torch.Generator(device=dev).manual_seed(1 + seed)
    rng = np.random.default_rng(1 + seed)
    t0, log, best, bstep, last_imp = time.time(), [], {}, {}, 0
    acc = dict(s=0., n=0)                       # mean training loss since the previous check (logged as 'train')

    def check(step):
        ev = {k: low_eval(net, D)[0] for k, D in Dho_list.items()}
        sc = crit(ev)
        trl = float(acc['s'] / acc['n']) if acc['n'] else None
        acc.update(s=0., n=0)
        log.append(dict(step=step, sec=time.time() - t0, hold=ev, score=sc, train=trl))
        imp = False
        for G, v in sc.items():
            if v < best.get(G, 1e9):
                best[G], bstep[G] = v, step
                save(net, f'{ftag}_{G}.pt', step=step)
                imp = imp or G == 'all'
        print(log_name, 'step', step, f'{time.time() - t0:.0f}s', {G: round(v, 4) for G, v in sc.items()}, flush=True)
        return imp

    def snap(step):
        RS.save(net=net.state_dict(), opt=opt.state_dict(), gen=gen.get_state(), rng=rng.bit_generator.state, log=log, best=best,
                bstep=bstep, last_imp=last_imp, step=step, sec=time.time() - t0)

    net.train()
    st = RS.load()
    if st is not None:
        net.load_state_dict(st['net'])
        log, best, bstep, last_imp, step = st['log'], st['best'], st['bstep'], st['last_imp'], st['step']
        if 'opt' in st:
            opt.load_state_dict(st['opt']), gen.set_state(st['gen'].cpu())
            rng.bit_generator.state = st['rng']
            _rng_restore(st)
        else:                                    # extension of a finished run: fresh AdamW, new data order
            gen.manual_seed(1 + seed + step)
            rng = np.random.default_rng(1 + seed + step)
            torch.manual_seed(seed + step)
        t0 = time.time() - st['sec']
        print(log_name, 'resumed at step', step, flush=True)
    else:
        check(0)
        step = 0
        snap(0)
    while step < bud['max'] and not (step and step - last_imp >= bud['pat']):
        step += 1
        cats = [LOW_TYPES[k] for k in rng.integers(0, len(LOW_TYPES), 8)]
        loss = 0
        for typ in cats:
            a, b, _ = low_ce(net, Dtr, typ, 256, gen, True)
            loss = loss + (a + b) / len(cats)
        acc['s'] = acc['s'] + loss.detach()
        acc['n'] += 1
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % bud['every'] == 0 or step == bud['max']:
            if check(step):
                last_imp = step
            snap(step)
            if step - last_imp >= bud['pat']:
                break
    res = dict(best=best, best_step=bstep, steps=step, sec=time.time() - t0, log=log)
    RS.finish(res)
    return res


# ---------------------------------------------------------------- df
class DFData:
    def __init__(self, names, sids, part, ncrop_hold=4):
        from b1.b2_df import tensors
        K = kref()
        xs, cs_, css, nhs, srow = [], [], [], [], []
        for nm, si in zip(names, sids):
            s = site_data(nm)[part]
            x, c, cs, nh = tensors(s, K['d']['st'], K['d']['a6'])
            xs.append(x.cpu()), cs_.append(c.cpu()), css.append(cs.cpu()), nhs.append(nh.cpu())
            srow += [si] * len(s)
            del x, c, cs
        self.x, self.c, self.cs, self.nh = torch.cat(xs), torch.cat(cs_), torch.cat(css), torch.cat(nhs)
        self.site = torch.tensor(srow, dtype=torch.long)
        self.sd = torch.tensor(torch.load(f'{OUT}/df_best.pt', map_location='cpu')['sd'], dtype=torch.float32)

    def crops(self, n, gen):
        from b1.b2_df import CROP
        b = torch.randint(0, self.x.shape[0], (n,), generator=gen)
        st0 = (torch.rand(n, generator=gen) * ((self.nh[b] - CROP) // 6).float()).long() * 6
        idx = st0[:, None] + torch.arange(CROP)
        xx = self.x[b[:, None], :, idx].transpose(1, 2) / self.sd[None, :, None]
        return (xx.to(dev), self.c[b[:, None], :, idx].transpose(1, 2).to(dev), (self.cs[b[:, None], idx] > 0).float().to(dev),
                self.site[b].to(dev))


def df_hold_set(D, seed=0, nb=4):
    g = torch.Generator().manual_seed(seed)
    return [D.crops(128, g) for _ in range(nb)]


@torch.no_grad()
def df_hl(net, hold, force_site=None):
    from b1.df import loss_fn
    torch.manual_seed(123)
    out = []
    for xx, cc, km, s in hold:
        net.site = s if force_site is None else torch.full_like(s, force_site)
        out += [loss_fn(net, xx, cc, km).item() for _ in range(4)]
    net.site = None
    return float(np.mean(out))


def train_df(net, Dtr, holds, lr, bud, seed, ftag, crit, log_name, force=None):
    """EMA 0.995, 128 crops per step (b2_df3); holds: {name: hold crops}; force: {name: site id to force} (Kasso readouts)."""
    from b1.df import loss_fn
    RS = Resume(ftag)
    fin = RS.finished()
    if fin is not None:
        print(log_name, 'already done', flush=True)
        return fin
    torch.manual_seed(seed)
    ema = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    gen = torch.Generator().manual_seed(1000 + seed)
    t0, log, best, bstep, last_imp = time.time(), [], {}, {}, 0
    force = force or {}
    acc = dict(s=0., n=0)

    def check(step):
        ev = {k: df_hl(ema, h, force.get(k)) for k, h in holds.items()}
        sc = crit(ev)
        trl = float(acc['s'] / acc['n']) if acc['n'] else None
        acc.update(s=0., n=0)
        log.append(dict(step=step, sec=time.time() - t0, hold=ev, score=sc, train=trl))
        imp = False
        for G, v in sc.items():
            if v < best.get(G, 1e9):
                best[G], bstep[G] = v, step
                save(ema, f'{ftag}_{G}.pt', step=step)
                imp = imp or G == 'all'
        print(log_name, 'step', step, f'{time.time() - t0:.0f}s', {G: round(v, 5) for G, v in sc.items()}, flush=True)
        return imp

    def snap(step):
        RS.save(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), gen=gen.get_state(), log=log, best=best,
                bstep=bstep, last_imp=last_imp, step=step, sec=time.time() - t0)

    st = RS.load()
    if st is not None:
        log, best, bstep, last_imp, step = st['log'], st['best'], st['bstep'], st['last_imp'], st['step']
        if 'opt' in st:
            net.load_state_dict(st['net']), ema.load_state_dict(st['ema']), opt.load_state_dict(st['opt']), gen.set_state(st['gen'].cpu())
            _rng_restore(st)
        else:                                    # extension of a finished run from its best EMA weights: fresh AdamW
            net.load_state_dict(st['net']), ema.load_state_dict(st['net'])
            gen.manual_seed(1000 + seed + step)
            torch.manual_seed(seed + step)
        t0 = time.time() - st['sec']
        print(log_name, 'resumed at step', step, flush=True)
    else:
        check(0)
        step = 0
        snap(0)
    while step < bud['max'] and not (step and step - last_imp >= bud['pat']):
        step += 1
        xx, cc, km, s = Dtr.crops(128, gen)
        net.site = s
        loss = loss_fn(net, xx, cc, km)
        net.site = None
        acc['s'] = acc['s'] + loss.detach()
        acc['n'] += 1
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), net.parameters()):
                pe.lerp_(p, 1 - 0.995)
        if step % bud['every'] == 0 or step == bud['max']:
            if check(step):
                last_imp = step
            snap(step)
            if step - last_imp >= bud['pat']:
                break
    res = dict(best=best, best_step=bstep, steps=step, sec=time.time() - t0, log=log)
    RS.finish(res)
    return res


# ---------------------------------------------------------------- pv / pc (small MLPs, Kasso normalisers)
def kasso_small():
    """the existing Kasso p_V (nod) and p_V2 count models: normalisers, input builders, DM."""
    from b1.b10_pv2 import load_pv2
    from b1.b9_gen import load_models
    return load_models()[('V', False)], load_pv2()


def pv_arrays(names, sids, years):
    from b1.b9_state import stack_years
    pm, _ = kasso_small()
    Z, Y, S = [], [], []
    for nm, si in zip(names, sids):
        yr = site_data(nm)['yr']
        X, pos, doy, cp, dp, y = stack_years([yr[Y_] for Y_ in years], 'V')
        Z.append(pm._mlp_in(X, pos, doy, cp, np.log(dp))), Y.append(y.astype(np.float32)), S.append(np.full(len(y), si))
    return (torch.tensor(np.concatenate(Z), device=dev), torch.tensor(np.concatenate(Y), device=dev),
            torch.tensor(np.concatenate(S), device=dev))


def pc_arrays(names, sids, years):
    from b1.b10_pv2 import stack
    _, cm = kasso_small()
    Z, Y, M, S = [], [], [], []
    for nm, si in zip(names, sids):
        yr = site_data(nm)['yr']
        X, y, dm = stack([yr[Y_] for Y_ in years])
        Z.append(cm._z(X).numpy()), Y.append(y), M.append(cm._mask(dm).numpy()), S.append(np.full(len(y), si))
    return tuple(torch.tensor(np.concatenate(a), device=dev) for a in (Z, Y, M, S))


def small_loss(mod, net, arr, idx=None, force_site=None):
    if mod == 'pv':
        Z, y, s = arr
        if idx is not None:
            Z, y, s = Z[idx], y[idx], s[idx]
        net.site = s if force_site is None else torch.full_like(s, force_site)
        out = F.binary_cross_entropy_with_logits(net(Z).squeeze(1), y)
    else:
        Z, y, Mk, s = arr
        if idx is not None:
            Z, y, Mk, s = Z[idx], y[idx], Mk[idx], s[idx]
        net.site = s if force_site is None else torch.full_like(s, force_site)
        out = F.cross_entropy(net(Z).masked_fill(~Mk, -1e9), y.long())
    net.site = None
    return out


def train_small(mod, net, tr, holds, lr, wd, ep, seed, ftag, crit, log_name, pat=10 ** 9, force=None):
    RS = Resume(ftag)
    fin = RS.finished()
    if fin is not None:
        print(log_name, 'already done', flush=True)
        return fin
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=wd)
    bs = 1024 if mod == 'pv' else 512
    n = len(tr[0])
    t0, log, best, bstep, last = time.time(), [], {}, {}, 0
    force = force or {}

    def check(e):
        with torch.no_grad():
            ev = {k: float(small_loss(mod, net, h, force_site=force.get(k))) for k, h in holds.items()}
        sc = crit(ev)
        log.append(dict(epoch=e, hold=ev, score=sc))
        imp = False
        for G, v in sc.items():
            if v < best.get(G, 1e9):
                best[G], bstep[G] = v, e
                save(net, f'{ftag}_{G}.pt', step=e, p=net.l1.in_features)
                imp = imp or G == 'all'
        return imp

    st = RS.load()
    e0 = 0
    if st is not None:
        net.load_state_dict(st['net']), opt.load_state_dict(st['opt'])
        log, best, bstep, last, e0 = st['log'], st['best'], st['bstep'], st['last'], st['epoch']
        t0 = time.time() - st['sec']
        _rng_restore(st)
    else:
        check(0)
    e = e0
    for e in range(e0 + 1, ep + 1):
        if e - 1 - last >= pat:
            break
        perm = torch.randperm(n, device=dev)
        for k in range(0, n, bs):
            loss = small_loss(mod, net, tr, perm[k:k + bs])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if check(e):
            last = e
        RS.save(net=net.state_dict(), opt=opt.state_dict(), log=log, best=best, bstep=bstep, last=last, epoch=e, sec=time.time() - t0)
        if e - last >= pat:
            break
    print(log_name, 'best', {G: round(v, 5) for G, v in best.items()}, 'epoch', bstep, f'{time.time() - t0:.0f}s', flush=True)
    res = dict(best=best, best_step=bstep, epochs=e, sec=time.time() - t0, log=log)
    RS.finish(res)
    return res


SMALL_WD = dict(pv=1e-4, pc=0.1)          # the Kasso models' chosen weight decay (b9_state C = 1e-4 for mlp; b10_pv2 'mlp wd=0.1')


# ============================================================ stages
TRY = tuple(range(2005, 2019))
HOY = (2019, 2020)


def kasso_readout(mod, net, kid, size):
    """Kasso holdout (selection), eval years are reported elsewhere (b13_eval); in-sample = Kasso train."""
    if mod == 'low':
        gs, r = low_eval(net, LowData([KASSO], [kid], 'ho'))
        return dict(hold=gs, hold_types=r)
    if mod == 'df':
        Dh = DFData([KASSO], [kid], 'ho')
        return dict(hold=df_hl(net, df_hold_set(Dh)))
    arr = (pv_arrays if mod == 'pv' else pc_arrays)([KASSO], [kid], HOY)
    with torch.no_grad():
        return dict(hold=float(small_loss(mod, net, arr, force_site=kid)))


def run_mod(col, seed, mod):
    """K: Kasso only from scratch. Other columns: pre -> zs / mix readout -> ft."""
    size = COLS[col]['size']
    sites = col_sites(col)
    os.makedirs(ODIR, exist_ok=True)
    konly = col == 'K' or COLS[col].get('konly', False)
    if COLS[col].get('sp'):
        return run_sp(col, seed, mod)
    if col == 'K-L' and mod in ('pv', 'pc'):
        print(col, mod, 'uses K', flush=True)
        return None
    final = f'{tag(col, mod, "K" if konly else "pre", seed)}.json'
    if os.path.exists(final):
        print(col, mod, seed, 'already done', flush=True)
        return json.load(open(final))
    res = dict(col=col, seed=seed, mod=mod, size=size, sites=sites)
    t0 = time.time()
    if konly:
        stage, names = 'K', [KASSO]
    else:
        stage, names = 'pre', sites
    sids = list(range(len(names)))
    kid = names.index(KASSO) if KASSO in names else None
    torch.manual_seed(seed)
    # -------- stage 1: K or pre
    if mod in ('low', 'df'):
        net = make_net(mod, len(names), size).to(dev)
        res['params'] = int(sum(p.numel() for p in net.parameters()))
        if mod == 'low':
            Dtr = LowData(names, sids, 'tr')
            holds = {}
            others = [n for n in names if n != KASSO]
            if others:
                holds['sites'] = LowData(others, [names.index(n) for n in others], 'ho')
            if kid is not None:
                holds['kasso'] = LowData([KASSO], [kid], 'ho')
            res['batch_share_kasso'] = (1 / len(names)) if kid is not None else 0.
            print(col, mod, 'params', res['params'], 'train seqs', Dtr.nseq, 'tokens', {t: len(v[0]) for t, v in Dtr.idx.items()}, flush=True)
            primary = 'kasso' if (konly or COLS[col].get('withK')) else 'sites'

            def crit(ev):
                out = {G: v for G, v in ev[primary].items()}
                if 'sites' in ev and primary == 'kasso' and col != 'K':
                    out['sites_all'] = ev['sites']['all']          # the other criterion (+K columns): kept as checkpoint *_sites_all
                return out
            bud = dict(BUDGET['K' if col == 'K' else 'pre']['low'])
            bud['max'] = COLS[col].get('pre_max', COLS[col].get('max', bud['max'])) if col != 'K' else bud['max']
            r = train_low(net, Dtr, holds, LR['low'], bud, seed, tag(col, mod, stage, seed), crit, f'{col}/{mod}/{stage}/s{seed}')
        else:
            Dtr = DFData(names, sids, 'tr')
            holds, force = {}, {}
            others = [n for n in names if n != KASSO]
            if others:
                holds['sites'] = df_hold_set(DFData(others, [names.index(n) for n in others], 'ho'))
            if kid is not None:
                holds['kasso'] = df_hold_set(DFData([KASSO], [kid], 'ho'))
            primary = 'kasso' if (konly or COLS[col].get('withK')) else 'sites'
            res['batch_share_kasso'] = (1 / len(names)) if kid is not None else 0.

            def crit(ev):
                out = dict(all=ev[primary])
                if 'sites' in ev and primary == 'kasso' and col != 'K':
                    out['sites_all'] = ev['sites']
                return out
            bud = dict(BUDGET['K' if col == 'K' else 'pre']['df'])
            bud['max'] = COLS[col].get('pre_max', COLS[col].get('max', bud['max'])) if col != 'K' else bud['max']
            print(col, mod, 'params', res['params'], 'train seqs', Dtr.x.shape[0], flush=True)
            r = train_df(net, Dtr, holds, LR['df'], bud, seed, tag(col, mod, stage, seed), crit, f'{col}/{mod}/{stage}/s{seed}')
            del Dtr
    else:
        tr = (pv_arrays if mod == 'pv' else pc_arrays)(names, sids, TRY)
        holds = {}
        others = [n for n in names if n != KASSO]
        if others:
            holds['sites'] = (pv_arrays if mod == 'pv' else pc_arrays)(others, [names.index(n) for n in others], HOY)
        if kid is not None:
            holds['kasso'] = (pv_arrays if mod == 'pv' else pc_arrays)([KASSO], [kid], HOY)
        primary = 'kasso' if (konly or COLS[col].get('withK')) else 'sites'
        net = make_net(mod, len(names), size, tr[0].shape[1]).to(dev)
        res['params'] = int(sum(p.numel() for p in net.parameters()))

        def crit(ev):
            out = dict(all=ev[primary])
            if 'sites' in ev and primary == 'kasso' and col != 'K':
                out['sites_all'] = ev['sites']
            return out
        b = BUDGET['K' if col == 'K' else 'pre'][mod]
        r = train_small(mod, net, tr, holds, LR[mod], SMALL_WD[mod], b['ep'], seed, tag(col, mod, stage, seed), crit,
                        f'{col}/{mod}/{stage}/s{seed}', pat=b.get('pat', 10 ** 9))
        res['n_train'] = int(len(tr[0]))
    res[stage] = {k: v for k, v in r.items() if k != 'log'}
    jdump(r['log'], f'{tag(col, mod, stage, seed)}_log.json')
    if konly:
        res['sec'] = time.time() - t0
        jdump(res, f'{tag(col, mod, stage, seed)}.json')
        return res
    # -------- zs / mix readout (Kasso holdout)
    groups_ = ['all'] if mod != 'low' else ['all', 'W3', 'W4', 'W5', 'A6', 'K']
    src = {}
    for G in groups_:
        f = f'{tag(col, mod, "pre", seed)}_{G}.pt'
        net, _ = load_net(mod, f, size)
        if kid is None:
            add_token(net)
            k_ = int(net.site0)
        else:
            k_ = kid
            net.site0.fill_(kid)
        save(net, f'{tag(col, mod, "zs", seed)}_{G}.pt', step=0, p=getattr(getattr(net, 'l1', None), 'in_features', None))
        src[G] = (f'{tag(col, mod, "zs", seed)}_{G}.pt', k_)
    net, _ = load_net(mod, src['all'][0], size)
    res['zs'] = kasso_readout(mod, net, src['all'][1], size)
    if mod == 'low':
        for G in ('W3', 'W4', 'W5', 'A6', 'K'):
            n2, _ = load_net(mod, src[G][0], size)
            res['zs'][f'hold_{G}_ckpt'] = kasso_readout(mod, n2, src[G][1], size)['hold'][G]
    # -------- ft on Kasso (lr grid; per group best over (lr, step), step 0 included)
    B = BUDGET['ft'][mod]
    ft, sel = ft_grid(col, mod, seed, size, src, B['lrs'], B, groups_)
    res['ft'] = dict(grid=ft, chosen=sel)
    res['sec'] = time.time() - t0
    jdump(res, f'{tag(col, mod, "pre", seed)}.json')
    print(col, mod, 's', seed, 'done', f'{res["sec"]:.0f}s', 'zs', res['zs'].get('hold'), 'ft', sel, flush=True)
    return res


def ft_grid(col, mod, seed, size, src, lrs, B, groups_):
    """fine-tune on Kasso for each lr from src['all'] = (checkpoint, Kasso site id); per group the best (lr, step), step 0
    included, is copied to tag(col, mod, 'ft', seed)_{G}.pt. B: the low / df budget (max, every, pat) or {'ep': epochs}."""
    kD = None
    ft = {}
    for lr in lrs:
        net, _ = load_net(mod, src['all'][0], size)
        k_ = src['all'][1]
        ftag = tag(col, mod, 'ft', seed, f'_lr{lr:g}')
        if mod == 'low':
            if kD is None:
                kD = (LowData([KASSO], [k_], 'tr'), LowData([KASSO], [k_], 'ho'))
            r = train_low(net, kD[0], {'kasso': kD[1]}, lr, B, seed, ftag, lambda ev: dict(ev['kasso']),
                          f'{col}/{mod}/ft{lr:g}/s{seed}')
        elif mod == 'df':
            if kD is None:
                kD = (DFData([KASSO], [k_], 'tr'), df_hold_set(DFData([KASSO], [k_], 'ho')))
            r = train_df(net, kD[0], {'kasso': kD[1]}, lr, B, seed, ftag, lambda ev: dict(all=ev['kasso']),
                         f'{col}/{mod}/ft{lr:g}/s{seed}')
        else:
            if kD is None:
                fn = pv_arrays if mod == 'pv' else pc_arrays
                kD = (fn([KASSO], [k_], TRY), fn([KASSO], [k_], HOY))
            r = train_small(mod, net, kD[0], {'kasso': kD[1]}, lr, SMALL_WD[mod], B['ep'], seed, ftag,
                            lambda ev: dict(all=ev['kasso']), f'{col}/{mod}/ft{lr:g}/s{seed}')
        jdump(r['log'], f'{ftag}_log.json')
        ft[f'{lr:g}'] = {k: v for k, v in r.items() if k != 'log'}
    sel = {}
    for G in groups_:
        lr_b = min(ft, key=lambda l: ft[l]['best'].get(G, 1e9))
        sel[G] = dict(lr=float(lr_b), step=ft[lr_b]['best_step'].get(G), hold=ft[lr_b]['best'].get(G))
        ck = torch.load(f'{tag(col, mod, "ft", seed, "_lr" + lr_b)}_{G}.pt', map_location='cpu', weights_only=False)
        torch.save(ck, f'{tag(col, mod, "ft", seed)}_{G}.pt')
    return ft, sel


# B13 supplement 2: shrink-and-perturb (Ash & Adams 2020, sec. 4) of ALL40's pretrained weights, then ft on Kasso
SP_GAMMA = 0.01
SP_FT = dict(low=dict(max=20000, every=250, pat=1000, lrs=(1e-4, 3e-4)), df=dict(max=20000, every=250, pat=1000, lrs=(1e-4, 3e-4)),
             pv=dict(ep=60, lrs=(1e-3, 3e-4)), pc=dict(ep=150, lrs=(1e-3, 3e-4)))   # pv / pc: own ft lrs, epochs = K's (user 2026-12-15)


def run_sp(col, seed, mod):
    """theta' = lam * theta_ALL40(pre, 'all' checkpoint) + gamma * theta_new (a fresh net of the same structure, its own init),
    every parameter incl. the site embedding; then the Kasso token = mean of the shrunk site tokens (B13 4.2); ft on Kasso."""
    lam, srcc, size = COLS[col]['sp'], COLS[col]['src'], COLS[col]['size']
    final = f'{tag(col, mod, "sp", seed)}.json'
    if os.path.exists(final):
        print(col, mod, seed, 'already done', flush=True)
        return json.load(open(final))
    os.makedirs(ODIR, exist_ok=True)
    t0 = time.time()
    res = dict(col=col, seed=seed, mod=mod, size=size, lam=lam, gamma=SP_GAMMA, src=srcc)
    groups_ = ['all'] if mod != 'low' else ['all', 'W3', 'W4', 'W5', 'A6', 'K']
    f0 = f'{tag(col, mod, "sp0", seed)}_all.pt'
    if not os.path.exists(f0):
        net, ck = load_net(mod, f'{tag(srcc, mod, "pre", seed)}_all.pt', size)
        torch.manual_seed(100000 + 1000 * int(round(10 * lam)) + seed)
        fresh = make_net(mod, ck['nsite'], size, ck.get('p')).to(dev)
        with torch.no_grad():
            for (n1, p1), (n2, p2) in zip(net.named_parameters(), fresh.named_parameters()):
                assert n1 == n2
                p1.mul_(lam).add_(SP_GAMMA * p2)
        add_token(net)
        save(net, f0, step=0, p=getattr(getattr(net, 'l1', None), 'in_features', None))
    net, _ = load_net(mod, f0, size)
    kid = int(net.site0)
    res['params'] = int(sum(p.numel() for p in net.parameters()))
    res['sp0'] = kasso_readout(mod, net, kid, size)
    # the reference for "blown up": K's loss at its step 0 (random init) on the same Kasso holdout
    kl = f'{tag("K", mod, "K", seed)}_log.json'
    if os.path.exists(kl):
        L0 = json.load(open(kl))[0]['score']
        res['K_init'] = L0
        h0 = res['sp0']['hold']
        hv = h0['all'] if isinstance(h0, dict) else h0
        kv = L0.get('all') if isinstance(L0, dict) else L0
        res['blown_up'] = bool(kv is not None and hv > kv)
        if res['blown_up']:
            print('WARNING', col, mod, seed, 'step-0 holdout', hv, '> K init', kv, flush=True)
    print(col, mod, 's', seed, 'sp0 holdout', res['sp0']['hold'], flush=True)
    B = SP_FT[mod]
    ft, sel = ft_grid(col, mod, seed, size, {'all': (f0, kid)}, B['lrs'], B, groups_)
    res['ft'] = dict(grid=ft, chosen=sel)
    res['sec'] = time.time() - t0
    jdump(res, final)
    print(col, mod, 's', seed, 'done', f'{res["sec"]:.0f}s', 'sp0', res['sp0'].get('hold'), 'ft', sel, flush=True)
    return res


def extend(col, seed, mod):
    """continue a pretraining that stopped at the old 40000-step cap up to COLS[col]['pre_max'] (user 2026-12-15).
    Starts from the best 'all' checkpoint (no optimiser state was kept: fresh AdamW); the earlier log / per-group bests carry
    over, so a group's checkpoint is only replaced when it improves. zs and ft are then redone from the new pretraining.
    Runs that had early-stopped before the cap are left as they are."""
    final = f'{tag(col, mod, "pre", seed)}.json'
    ftag = tag(col, mod, 'pre', seed)
    RS = Resume(ftag)
    if os.path.exists(final):
        r = json.load(open(final))
        p = r['pre']
        if p['steps'] < BUDGET['pre'][mod]['max'] or p['steps'] >= COLS[col]['pre_max'] or p.get('extended'):
            print(col, mod, seed, 'not extended: steps', p['steps'], flush=True)
            return
        if RS.load() is None:
            ck = torch.load(f'{ftag}_all.pt', map_location=dev, weights_only=False)
            log = json.load(open(f'{ftag}_log.json'))
            RS.save(net=ck['net'], log=log, best=p['best'], bstep=p['best_step'], last_imp=p['steps'], step=p['steps'],
                    sec=p['sec'], extended_from=p['steps'], from_step=p['best_step']['all'])
            print(col, mod, seed, 'extension state from step', p['best_step']['all'], 'weights; counter', p['steps'], flush=True)
        for f in [final, f'{ftag}_done.json'] + glob.glob(f'{tag(col, mod, "ft", seed)}_lr*_done.json') + \
                glob.glob(f'{tag(col, mod, "ft", seed)}_lr*_state.pt'):
            if os.path.exists(f):
                os.remove(f)
    r = run_mod(col, seed, mod)
    r['pre']['extended'] = True
    jdump(r, final)


def main():
    if sys.argv[1] == 'extend':
        col, seed = sys.argv[2], int(sys.argv[3])
        for mod in sys.argv[4].split(','):
            extend(col, seed, mod)
            torch.cuda.empty_cache()
        return
    if sys.argv[1] == 'run':
        col, seed = sys.argv[2], int(sys.argv[3])
        for mod in sys.argv[4].split(','):
            run_mod(col, seed, mod)
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
