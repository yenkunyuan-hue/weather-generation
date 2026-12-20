"""B16 regular evaluation: R-tail (base A, rule sB12, b15r_gen) with one part replaced per column; same random seeds as R-tail.
lower columns  S1 = R-tail's files | P S3 S12 S2 (+ -P): other exactness step | D-*: DF3 | W-*: W3-W5 | S4: daily means -> hourly directly
upper columns  Ca-* Cc Cac: TopM / TopJ | 'U+L' (e.g. Ca-1+W-1): both
python -m b1.b16_gen COL GROUP[,GROUP]      -> b1/out/b16/gen/FULL_{COL}_s0_{GROUP}.npz (+ .json)"""
import os
import sys
import time

import torch

import b1.b15r_gen as R
import b1.b15s_gen as S
from b1.b15core import N6, load_net
from b1.b16_lib import GD, LOCK, LOWER, MD, UPPER, load_df, patch_mods, sample_lock

G13, dev, H = R.G13, R.dev, R.H
SM = bool(os.environ.get('B16_SMOKE'))


def parts(col):
    u = [c for c in col.split('+') if c in UPPER]
    lo = [c for c in col.split('+') if c not in UPPER]
    assert all(c.split('@')[0] in LOWER for c in lo) and len(u) <= 1 and len(lo) <= 1, col
    return (u or [None])[0], (lo or ['S1'])[0]


class Re16(R.Re):
    def __init__(self, col, seed, years, nsamp, gseed):
        self.up, self.lo = parts(col)
        super().__init__('R-tail', seed, years, nsamp, gseed)
        self.L, self.sm = LOCK.get(self.lo, (3, 0))
        n = load_df(self.lo, dev)
        if n is not None:
            self.M.df = n
        if self.up:
            self.mnet, self.jnet = (load_net(f'{MD}/{self.up}_{k}.pt', dev) for k in 'MJ')
        if self.lo == 'S4':
            from b1.b16_s4 import cond4, load4, sample4
            self.s4, self.sd4 = load4()
            self.c4, self.f4 = cond4, sample4
            G = self.G
            ks = G.k_split
            G.k_split = lambda typ, i: ks(typ, i) if typ in ('K1', 'K2a', 'K2b') else None
            G.w_split4 = lambda s, i: None
            G.low_draw = lambda typ, i, ncls=None: (None, torch.zeros(G.B, device=dev))

    def states(self, r, d0, d1, dm, six, cp):
        if self.lo == 'S4':
            return torch.zeros(len(r), 8 * (d1 - d0), device=dev)
        return super().states(r, d0, d1, dm, six, cp)

    def df2(self, h0n, h1n, hk, A, ts, y):
        if self.lo == 'S4':
            return self.df4(h0n, h1n, A, ts, y)
        if (self.L, self.sm) == (3, 0):
            return super().df2(h0n, h1n, hk, A, ts, y)
        X3 = ts.hk[3][..., 0]
        st_ = {}

        def samp(net, cond, cs, sd, x, steps, x0k=None):
            # rows in the order of the chunks of df2
            k = st_.setdefault('k', 0)
            z = slice(k, k + len(cond))
            st_['k'] = k + len(cond)
            h0 = max(h0n // 144 - 1, 0) * 144
            V3r = X3[z, h0 // 3:hk // 3].repeat_interleave(3, 1)
            d, dk, v = sample_lock(net, cond, cs, V3r, sd, x, steps, self.L, self.sm, x0k, h0n - h0)
            st_.setdefault('v', []).append(v[:, h0n - h0:h1n - h0])
            return d, dk
        old = R.sample_x
        R.sample_x = samp
        try:
            super().df2(h0n, h1n, hk, A, ts, y)
        finally:
            R.sample_x = old
        A['v'][:, h0n:h1n] = torch.cat(st_['v'])

    def df4(self, h0n, h1n, A, ts, y):
        """S4: hours [h0n, h1n) from the daily means; the segment before h0n held."""
        h0 = max(h0n // 144 - 1, 0) * 144
        a, e = h0 // 24, h1n // 24
        dm = ts.hk[24][..., 0]
        c = self.c4(dm, self.ndy[y], ts.doya[:, :H], ts.hoda[:, :H])[..., h0:h1n]
        for k in range(0, len(y), R.DFB):
            z = slice(k, k + R.DFB)
            v, x0 = self.f4(self.s4, self.sd4, c[z], dm[z, a:e], A['x'][z, :1, h0:h1n], G13.DFSTEPS, A['x0'][z, :1, h0:h0n] if h0n > h0 else None, h0n - h0)
            A['x0'][z, 0, h0n:h1n] = x0[:, 0, h0n - h0:]
            A['v'][z, h0n:h1n] = v[:, h0n - h0:]
        V3 = A['v'][:, h0n:h1n].reshape(len(y), -1, 3).mean(-1)
        ts.hk[3][:, h0n // 3:h1n // 3, 0] = V3
        A['c3'][:, h0n // 3:h1n // 3] = (V3 < R.CALM).float()


def main(col, grps):
    t0 = time.time()
    os.makedirs(GD, exist_ok=True)
    patch_mods(G13, parts(col)[1])
    R.GDIR, R.Re = GD, Re16
    if SM:
        gy = R.groups
        R.groups = lambda g: (gy(g)[0][:2], 2)
        R.TRYMAX = 2
    R.run_col(col, 0, grps)
    print(col, grps, f'{time.time() - t0:.0f}s', flush=True)


def comb(grps):
    """best lower column + best calm upper column (chosen on the holdout source years, b16_met.best)."""
    import json
    from b1.b16_lib import BD
    b = json.load(open(f'{BD}/best.json'))
    main(f"{b['upper']}+{b['lower'][0]}", grps)


if __name__ == '__main__':
    if sys.argv[1] == 'comb':
        comb(sys.argv[2].split(','))
    else:
        main(sys.argv[1], sys.argv[2].split(','))
