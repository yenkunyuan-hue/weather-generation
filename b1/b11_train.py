"""B11 TopNet training (sections 3 and 4). Same structure / hyper-parameters / tokens / bins as the current TopNet
(B3 'B3' variant: T1-T4 tau + S5 sign, no calm tokens; AdamW 3e-4, wd 0.01, 8 x 256 tokens per step, token drop 0.1).
Training windows = the 6 phases of the continuous 2005-2018 run (all overlapping 6-d windows, as the current TopNet),
restricted to windows whose centre falls in the selected years (and season). Early stop on the holdout 2019-20 CE only.

python -m b1.b11_train NAME YEARS SEASON SEED [INIT FREEZE]
    YEARS  'all' or comma list;  SEASON all | djf | nondjf;  INIT = checkpoint name to fine-tune from (lr grid, best on holdout)
    FREEZE 0 | 1 (1: only the output heads, the fine embedding and the doy (cond) MLP train)
-> b1/out/b11/top_NAME.pt, top_NAME.json
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from b1.b3core import TI_TOP, TState3, TopNet, build_top, targets_np
from b1.b4_prep import load
from b1.core import TState, nparams
from b1.prep import OUT

dev = os.environ.get('B1_DEV', 'cuda')
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', os.environ.get('SLURM_CPUS_PER_TASK', 8))))
ODIR = f'{OUT}/b11'
TYPES = ['T1', 'T2', 'T3', 'T4', 'S5']
NCAT, PER = 8, 256
MAXSTEP = int(os.environ.get('B11_MAXSTEP', 6000))
EVERY = 100
PATIENCE = int(os.environ.get('B11_PATIENCE', 1500))


def year_groups():
    """section 3: n < 14 -> 3 random groups of training years (fixed seeds)."""
    yrs = list(range(2005, 2019))
    out = {}
    for n in (3, 5, 7, 10):
        rng = np.random.default_rng(1100 + n)
        out[n] = [sorted(int(y) for y in rng.choice(yrs, n, replace=False)) for _ in range(3)]
    out[14] = [yrs] * 3
    return out


def seg_meta(q, n6):
    """centre year / month of each 6-d window of a sequence."""
    t = q['t0'] + np.arange(n6) * 144 + 72
    Y = t.astype('datetime64[Y]').astype(int) + 1970
    Mo = t.astype('datetime64[M]').astype(int) % 12 + 1
    return Y, Mo


def season_ok(Mo, season):
    djf = np.isin(Mo, (12, 1, 2))
    return np.ones_like(djf) if season == 'all' else djf if season == 'djf' else ~djf


def index(seqs, bins, years=None, season='all'):
    out = {}
    for t in TYPES:
        bb, ii, cc, ff = [], [], [], []
        for b, q in enumerate(seqs):
            d = q['b3']['tok'][t]
            n6 = len(d['ok'])
            Y, Mo = seg_meta(q, n6)
            keep = d['ok'] & season_ok(Mo, season)
            if years is not None:
                keep &= np.isin(Y, years)
            if 'ndays' in q:
                keep &= np.arange(n6) * 6 + 6 <= q['ndays']
            i = np.nonzero(keep)[0]
            c, f = targets_np(bins, t, d, i)
            bb.append(np.full(len(i), b)), ii.append(i), cc.append(c), ff.append(f)
        T = lambda z: torch.tensor(np.concatenate(z), dtype=torch.long, device=dev)
        out[t] = (T(bb), T(ii), T(cc), T(ff))
    return out


def state(seqs, st):
    ts = TState3(TState(seqs, st, dev), seqs, dev)
    ts.calm_on = False
    return ts


def ce_batch(net, ts, typ, b, i, c, f, drop=None):
    x, role, m, cond = build_top(ts, typ, b, i, drop)
    tt = torch.full((len(c),), TI_TOP[typ], device=dev)
    lc, lf = net(x, role, m, cond, tt, c)
    a = F.cross_entropy(lc, c, reduction='sum')
    mk = f >= 0
    bf = F.cross_entropy(lf[mk], f[mk], reduction='sum') if mk.any() else torch.zeros((), device=dev)
    return a, bf, len(c), int(mk.sum())


@torch.no_grad()
def evaluate(net, ts, idx):
    """full CE per type (coarse + fine per token); score = mean over types (the B3 'hold_mean')."""
    net.eval()
    res = {}
    for t in TYPES:
        b, i, c, f = idx[t]
        A = Bf = 0.
        n = nf = 0
        for s in range(0, len(b), 4096):
            a, bb, k, kf = ce_batch(net, ts, t, b[s:s + 4096], i[s:s + 4096], c[s:s + 4096], f[s:s + 4096])
            A, Bf, n, nf = A + float(a), Bf + float(bb), n + k, nf + kf
        res[t] = (A / max(n, 1), (Bf / nf) if nf else None, n)
    net.train()
    return res


def score(r):
    return float(np.mean([a + (b or 0) for a, b, _ in r.values()]))


def set_freeze(net, freeze):
    for nm, p in net.named_parameters():
        p.requires_grad = (not freeze) or nm.startswith(('head_c', 'head_f', 'e_c', 'cin'))


def fit(net, ts_tr, i_tr, ts_ho, i_ho, lr, seed, tag, path):
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    gen = torch.Generator(device=dev).manual_seed(seed + 1)
    rng = np.random.default_rng(seed + 1)
    log, best, bstep, t0 = [], 1e9, 0, time.time()
    h0 = score(evaluate(net, ts_ho, i_ho))
    log.append(dict(step=0, hold=h0))
    if h0 < best and path:
        best, bstep = h0, 0
        torch.save(dict(net=net.state_dict(), step=0), path)
    for step in range(1, MAXSTEP + 1):
        cats = [TYPES[k] for k in rng.integers(0, len(TYPES), NCAT)]
        loss = 0
        for t in cats:
            b, i, c, f = i_tr[t]
            sel = torch.randint(0, len(b), (PER,), device=dev, generator=gen)
            drop = (torch.rand(PER, 2, device=dev, generator=gen) < 0.1).float()
            a, bf, k, kf = ce_batch(net, ts_tr, t, b[sel], i[sel], c[sel], f[sel], drop)
            loss = loss + (a / k + (bf / max(kf, 1))) / len(cats)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % EVERY == 0:
            hm = score(evaluate(net, ts_ho, i_ho))
            log.append(dict(step=step, sec=time.time() - t0, loss=float(loss.detach()), hold=hm))
            if hm < best:
                best, bstep = hm, step
                torch.save(dict(net=net.state_dict(), step=step), path)
            if step % 500 == 0:
                print(tag, 'lr', lr, 'step', step, f'{time.time() - t0:.0f}s', 'loss', round(float(loss), 4), 'hold', round(hm, 4),
                      'best', round(best, 4), '@', bstep, flush=True)
            if step - bstep >= PATIENCE:
                break
    return best, bstep, log


def main():
    name, ys, season, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    init = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] not in ('-', '') else None
    freeze = len(sys.argv) > 6 and sys.argv[6] == '1'
    os.makedirs(ODIR, exist_ok=True)
    t0 = time.time()
    d = load()
    st, bins = d['st'], d['bins3']
    import re
    mm = re.fullmatch(r'n(\d+)g(\d)', ys)
    years = year_groups()[int(mm[1])][int(mm[2])] if mm else None if ys == 'all' else [int(y) for y in ys.split(',')]
    ts_tr, ts_ho = state(d['tr'], st), state(d['ho'], st)
    i_tr = index(d['tr'], bins, years, season)
    i_ho = index(d['ho'], bins, None, season)
    evs = [d['ev'][Y] for Y in sorted(d['ev'])]
    ts_ev = state(evs, st)
    i_ev = index(evs, bins, None, season)
    i_in = index(d['tr'], bins, years, season)
    ntok = {t: len(v[0]) for t, v in i_tr.items()}
    print(name, 'years', years, 'season', season, 'seed', seed, 'init', init, 'freeze', freeze, 'train tokens', ntok,
          'holdout', {t: len(v[0]) for t, v in i_ho.items()}, flush=True)
    path = f'{ODIR}/top_{name}.pt'
    if init is None:
        torch.manual_seed(seed)
        net = TopNet().to(dev)
        set_freeze(net, False)
        best, bstep, log = fit(net, ts_tr, i_tr, ts_ho, i_ho, 3e-4, seed, name, path)
        lr_sel, grid = 3e-4, None
    else:
        grid = {}
        for lr in (3e-4, 1e-4, 3e-5):
            net = TopNet().to(dev)
            net.load_state_dict(torch.load(f'{ODIR}/top_{init}.pt', map_location=dev)['net'])
            set_freeze(net, freeze)
            p = f'{ODIR}/top_{name}_lr{lr:g}.pt'
            b_, s_, l_ = fit(net, ts_tr, i_tr, ts_ho, i_ho, lr, seed, f'{name}', p)
            grid[lr] = dict(best=b_, step=s_, log=l_)
        lr_sel = min(grid, key=lambda k: grid[k]['best'])
        os.replace(f'{ODIR}/top_{name}_lr{lr_sel:g}.pt', path)
        for lr in grid:
            if lr != lr_sel and os.path.exists(f'{ODIR}/top_{name}_lr{lr:g}.pt'):
                os.remove(f'{ODIR}/top_{name}_lr{lr:g}.pt')
        best, bstep, log = grid[lr_sel]['best'], grid[lr_sel]['step'], grid[lr_sel]['log']
    net = TopNet().to(dev)
    net.load_state_dict(torch.load(path, map_location=dev)['net'])
    R = dict(name=name, years=years, season=season, seed=seed, init=init, freeze=freeze, lr=lr_sel, best_step=bstep,
             hold=evaluate(net, ts_ho, i_ho), eval=evaluate(net, ts_ev, i_ev), insample=evaluate(net, ts_tr, i_in),
             train_tokens=ntok, params=nparams(net), log=log, sec=time.time() - t0,
             lr_grid=({str(k): dict(best=v['best'], step=v['step']) for k, v in grid.items()} if grid else None))
    for k in ('hold', 'eval', 'insample'):
        R[f'{k}_score'] = score(R[k])
    json.dump(R, open(f'{ODIR}/top_{name}.json', 'w'), indent=1, default=float)
    print(name, 'done', f'{time.time() - t0:.0f}s', 'best step', bstep, 'lr', lr_sel, 'hold', round(R['hold_score'], 4),
          'eval', round(R['eval_score'], 4), 'in', round(R['insample_score'], 4), flush=True)


def evalce(name, season):
    """CE of an existing model on the segments of one season (section 4: S2 = n14 models and S3 on DJF)."""
    d = load()
    st, bins = d['st'], d['bins3']
    net = TopNet().to(dev).eval()
    net.load_state_dict(torch.load(f'{ODIR}/top_{name}.pt', map_location=dev)['net'])
    evs = [d['ev'][Y] for Y in sorted(d['ev'])]
    R = dict(name=name, season=season)
    for k, seqs in (('hold', d['ho']), ('eval', evs), ('insample', d['tr'])):
        R[k] = evaluate(net, state(seqs, st), index(seqs, bins, None, season))
        R[f'{k}_score'] = score(R[k])
    json.dump(R, open(f'{ODIR}/top_{name}_ce_{season}.json', 'w'), indent=1, default=float)
    print(name, season, {k: round(R[f'{k}_score'], 4) for k in ('hold', 'eval', 'insample')}, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'evalce':
        for nm in sys.argv[3:]:
            evalce(nm, sys.argv[2])
    else:
        main()
