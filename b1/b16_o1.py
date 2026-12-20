"""B16 O-1d: real daily means (and everything above), K lower chain of R-tail (K+nb states, no 24-d knob) -> 3-h skeleton -> hourly.
python -m b1.b16_o1 skel NAME [WCOL]   NAME tr (2005-2018 x 15, pool of D / W) | ho (2019-2020 x 16, their holdout pool) | o1 (2019-2025 x 8)
                                        -> b1/out/b16/skel/{NAME}[_WCOL].pt
python -m b1.b16_o1 df COL[,COL..]     hourly samples of all o1 rows, common x_T  -> b1/out/b16/gen/O1_{COL}.npz
"""
import os
import sys
import time

import numpy as np
import torch

import b1.b15_gen as GEN
from b1.b16_lib import GD, KD, LOCK, load_df, patch_mods, sample_lock, w_of
from b1.core import KINDS

dev = GEN.dev
G13 = GEN.G13
SM = bool(os.environ.get('B16_SMOKE'))
SK = dict(tr=(list(range(2005, 2019)), 15, 500000), ho=([2019, 2020], 16, 600000), o1=(list(range(2019, 2026)), 8, 0))
if SM:
    SK = dict(tr=([2005, 2006], 2, 500000), ho=([2019, 2020], 2, 600000), o1=([2019, 2020], 2, 0))


def skel(name, wcol=''):
    path = f'{KD}/{name}' + (f'_{wcol}' if wcol else '') + '.pt'
    if os.path.exists(path):
        return
    os.makedirs(KD, exist_ok=True)
    patch_mods(G13, wcol)
    from b1.b2_df import cond2
    ys, ns, s0 = SK[name]
    Y_, rows, t0, P = GEN.all_years(), [(y, j) for y in ys for j in range(ns)], time.time(), []
    for a in range(0, len(rows), 105):
        rr = rows[a:a + 105]
        torch.manual_seed(7 + s0 + a), np.random.seed(7 + s0 + a)
        seqs = [Y_[y] for y, _ in rr]
        G, M, _ = GEN.batch('K+nb-nk', 0, seqs, np.zeros((len(rr), 12)), 7 + s0 + a, 'O1')
        G.a6()
        GEN.knob_from3(G)
        ts, H = G.ts, 8784
        cs = torch.tensor(np.stack([np.pad(q['cs'][:H], (0, max(0, H - len(q['cs'])))) for q in seqs]), dtype=torch.float32, device=dev)
        o = dict(cond=cond2(ts, G13.data()['D']['a6'], cs).half().cpu(), cs=cs.cpu(), V3=ts.hk[3][..., 0].cpu(), c3=ts.c3.cpu(), dead=G.mdead_row.cpu(),
                 A6=ts.A6.cpu(), hk={K: ts.hk[K].cpu() for K in KINDS if K > 2})
        P.append(o)
        print('skel', name, wcol, a + len(rr), '/', len(rows), f'{time.time() - t0:.0f}s dead', G.mdead_row.sum(1).mean().item(), flush=True)
        del G, ts
        torch.cuda.empty_cache()
    cat = lambda k: torch.cat([p[k] for p in P])
    Z = {k: cat(k) for k in P[0] if k != 'hk'}
    Z['hk'] = {K: torch.cat([p['hk'][K] for p in P]) for K in P[0]['hk']}
    Z.update(years=[y for y, _ in rows], ys=ys, ns=ns)
    torch.save(Z, path + '.tmp')
    os.replace(path + '.tmp', path)


def df(cols):
    os.makedirs(GD, exist_ok=True)
    for col in cols:
        path = f'{GD}/O1_{col}.npz'
        if os.path.exists(path):
            continue
        t0 = time.time()
        if col == 'S4':
            from b1.b16_s4 import o1
            o1(path)
            continue
        wc = w_of(col)
        if wc:
            skel('o1', wc)
        Z = torch.load(f'{KD}/o1' + (f'_{wc}' if wc else '') + '.pt', map_location='cpu', weights_only=False)
        M = G13.Mods('K_K_s0')
        net = load_df(col, dev) or M.df
        L, sm = LOCK.get(col, (3, 0))
        g = torch.Generator(device=dev).manual_seed(16)
        B, H = Z['cs'].shape
        V = []
        for a in range(0, B, 8):
            s = slice(a, a + 8)
            V3r = Z['V3'][s].to(dev).repeat_interleave(3, 1)
            x = torch.randn(len(V3r), 2, H, device=dev, generator=g)
            _, _, v = sample_lock(net, Z['cond'][s].float().to(dev), Z['cs'][s].to(dev), V3r, M.sd, x, G13.DFSTEPS, L, sm)
            V.append(v.cpu().numpy())
        np.savez(path + '.tmp.npz', v=np.concatenate(V), V3=Z['V3'].numpy(), c3=Z['c3'].numpy().astype(np.int8), dead=Z['dead'].numpy(),
                 years=np.array(Z['ys']), nsamp=Z['ns'])
        os.replace(path + '.tmp.npz', path)
        print('O1', col, f'{time.time() - t0:.0f}s', flush=True)


def check():
    """the new sampler at lock 3 h / flat gives the numbers of the old one; spline means exact and smooth."""
    from b1.b15s_gen import sample_x
    Z = torch.load(f'{KD}/o1.pt', map_location='cpu', weights_only=False)
    M = G13.Mods('K_K_s0')
    c, cs = Z['cond'][:4, :, :1200].float().to(dev), Z['cs'][:4, :1200].to(dev)
    V3r = Z['V3'][:4, :400].to(dev).repeat_interleave(3, 1)
    x = torch.randn(4, 2, 1200, device=dev)
    d, dk = sample_x(M.df, c, cs, M.sd, x, 20)
    e, ek, v = sample_lock(M.df, c, cs, V3r, M.sd, x, 20)
    print('same as before', float((d - e).abs().max()), float((dk - ek).abs().max()), float((V3r * (1 + d) - v).abs().max()))
    x0 = torch.stack([d / M.sd[0], dk / M.sd[1]], 1)
    for nm, (L, sm) in LOCK.items():
        if L:
            for n0 in (0, 144):
                _, _, v = sample_lock(M.df, c, cs, V3r, M.sd, x, 20, L, sm, x0[:, :, :n0] if n0 else None, n0)
                f = lambda a: a.reshape(4, -1, L).mean(-1)
                print(nm, 'n0', n0, 'max error of the locked means', float((f(v)[:, n0 // L:] - f(V3r)[:, n0 // L:]).abs().max()), 'min v', float(v.min()),
                      '3-h mean error sd', float((v - V3r)[:, n0:].reshape(4, -1, 3).mean(-1).std()), 'std dv', float(v.diff().std()))


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'skel':
        skel(*a[1:])
    elif a[0] == 'df':
        df(a[1].split(','))
    else:
        check()
