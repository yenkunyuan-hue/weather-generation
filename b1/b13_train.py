"""Starting nets of the stages below the daily mean, trained from scratch on Kasso 2005-2018 (checkpoints by the 2019-2020 loss).
  low   one token network for W3 / W4 / W5 (wind means 12 / 6 / 3 h), K1..K5 (solar) and A6 (amplitude); one checkpoint per group.
        W3 / W4 / W5 are then fine-tuned by b20_w, A6 by b21_ar; K is used as it is.
  df    hourly diffusion net (wind deviation, solar clearness); fine-tuned by b19_dr, then b21_ar.
The e_site embedding has one row (a single site).
python -m b1.b13_train low | df     -> b1/out/b13/m/K_{low,df}_K_s0_{GROUP}.pt"""
import copy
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


def jdump(o, f):
    os.makedirs(os.path.dirname(f), exist_ok=True)
    tmp = f'{f}.{os.getpid()}'
    json.dump(o, open(tmp, 'w'), indent=1, default=float)
    os.replace(tmp, f)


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


COLS = {'K': dict(size='base')}
SIZE = {'low': {'base': dict(d=96, heads=4, nblk=3, p=0.1)}, 'df': {'base': dict(d=96, nblk=6)}}
BUDGET = dict(low=dict(max=3300, every=500, pat=10 ** 9), df=dict(max=4000, every=500, pat=10 ** 9))
LR = dict(low=3e-4, df=2e-4)
if SMOKE:
    BUDGET = dict(low=dict(max=4, every=2, pat=10 ** 9), df=dict(max=4, every=2, pat=10 ** 9))


def tag(col, mod, stage, seed):
    return f'{ODIR}/{col}_{mod}_{stage}_s{seed}'


def make_net(mod, nsite, size):
    return SiteLow(nsite, **SIZE['low'][size]) if mod == 'low' else SiteDF(nsite, **SIZE['df'][size])


def save(net, f, **extra):
    torch.save(dict(net=net.state_dict(), nsite=net.e_site.weight.shape[0], site0=int(net.site0), **extra), f)


def load_net(mod, f, size='base'):
    ck = torch.load(f, map_location=dev, weights_only=False)
    net = make_net(mod, ck['nsite'], size).to(dev)
    net.load_state_dict(ck['net'])
    net.site0.fill_(ck['site0'])
    return net, ck


# ============================================================ data
_KREF = {}
BUILD = {'f': None}                              # token builder of the low nets when it is not b9_low.build9 (b20_w, b21_ar)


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
    build9 = BUILD['f'] or build9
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
        self.sd = torch.tensor(torch.load(f'{OUT}/df_sd.pt', map_location='cpu')['sd'], dtype=torch.float32)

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

# ============================================================ run
def run(mod, seed=0):
    f = tag('K', mod, 'K', seed)
    os.makedirs(ODIR, exist_ok=True)
    if os.path.exists(f'{f}.json'):
        print(mod, 'already done', flush=True)
        return
    torch.manual_seed(seed)
    net = make_net(mod, 1, 'base').to(dev)
    if mod == 'low':
        r = train_low(net, LowData([KASSO], [0], 'tr'), {'kasso': LowData([KASSO], [0], 'ho')}, LR['low'], BUDGET['low'], seed, f,
                      lambda ev: dict(ev['kasso']), mod)
    else:
        r = train_df(net, DFData([KASSO], [0], 'tr'), {'kasso': df_hold_set(DFData([KASSO], [0], 'ho'))}, LR['df'], BUDGET['df'], seed, f,
                     lambda ev: dict(all=ev['kasso']), mod)
    jdump(r, f'{f}.json')


if __name__ == '__main__':
    run(sys.argv[1])
