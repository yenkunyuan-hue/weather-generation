"""B19 full chain (regular evaluation): R-tail as is (b16_gen, no B18 intra-day rule), same random numbers as B16; columns:
  FC-D    existing W3-W5 + DR-c       FC-Dp    existing W3-W5 + DR-p
  FC-WL03 WL-0.3 + existing DF3       FC-WL1   WL-1 + existing DF3
  FC-WL03D WL-0.3 + DR-c              FC-WL1D  WL-1 + DR-c
  suffix @500: the step-500 checkpoints (5.3 quick check).
DR in R-tail: f = I(m, 3) on the whole known 3-h prefix of the year (hour 0 .. hk), at every DF call (so after a block re-run the
line around the seam is recomputed from the current skeleton). Hours already accepted before h0n are held at their v: their held x0 is
converted to r with the current line (r = d - g), so their v does not change.
python -m b1.b19_gen COL GROUP[,GROUP]     -> b1/out/b19/gen/FULL_{COL}_s0_{GROUP}.npz (+ .json)"""
import os
import sys

os.environ.setdefault('B16_BD', 'b1/out/b19')

import torch                    # noqa: E402

import b1.b16_lib as L          # noqa: E402
import b1.b19_dr as DR          # noqa: E402

COLS = {'FC-D': ('', 'DR-c'), 'FC-Dp': ('', 'DR-p'), 'FC-WL03': ('WL-0.3', ''), 'FC-WL1': ('WL-1', ''),
        'FC-WL03D': ('WL-0.3', 'DR-c'), 'FC-WL1D': ('WL-1', 'DR-c'),
        'FC-WL1Dx': ('WL-1@500', 'DR-c')}                                  # quick check: WL-1 step 500 + DR-c chosen step


def spec(col):
    b, _, s = col.partition('@')
    w, d = COLS[b]
    return (f'{w}@{s}' if w and s and '@' not in w else w), (f'{d}@{s}' if d and s else d)


def register():
    for c in COLS:
        for s in ('', '@500'):
            if c + s not in L.LOWER:
                L.LOWER.append(c + s)
    old = L.w_of
    L.w_of = lambda col: spec(col)[0] if col.split('@')[0] in COLS else old(col)


register()
import b1.b16_gen as G16        # noqa: E402
import b1.b15r_gen as R         # noqa: E402
import b1.b2_df as B2           # noqa: E402

dev = 'cuda'
BASE = G16.Re16


class Re19(BASE):
    def __init__(self, col, seed, years, nsamp, gseed):
        super().__init__(col, seed, years, nsamp, gseed)
        d = spec(self.lo)[1] if self.lo.split('@')[0] in COLS else ''
        self.dr = None
        if d:
            b, _, s = d.partition('@')
            self.dr, ck = DR.load_dr(f'{DR.MD}/{b}@{s}.pt' if s else f'{DR.MD}/{b}.pt')
            self.dr_sd, self.dr_kind = ck['sd'], ck['kind']
            print('DR', d, self.dr_kind, 'sd', self.dr_sd, flush=True)

    def df2(self, h0n, h1n, hk, A, ts, y):
        if self.dr is None:
            return super().df2(h0n, h1n, hk, A, ts, y)
        B = len(y)
        X3 = ts.hk[3][..., 0]
        know = hk // 3
        h0 = max(h0n // 144 - 1, 0) * 144
        f = torch.tensor(DR.interp_means(X3[:, :know].double().cpu().numpy(), 3, self.dr_kind), dtype=torch.float32, device=dev)[:, h0:hk]
        self.fneg = getattr(self, 'fneg', 0) + int((f[:, max(h0n - h0, 0):h1n - h0] < 0).sum())
        V3r = X3[:, h0 // 3:know].repeat_interleave(3, 1)
        gl = DR.gline(f, V3r)
        sdM = self.M.sd
        st_ = {}
        c2 = B2.cond2

        def cond(sl, a6, cs):
            c = c2(sl, a6, cs)
            fc = torch.full((c.shape[0], 1, c.shape[-1]), DR.fchan(5.), device=c.device)
            fc[:, 0, :f.shape[1]] = DR.fchan(f[:, :c.shape[-1]])
            return torch.cat([c, fc], 1)

        def samp(net, cnd, cs, sd, x, steps, x0k=None):
            k = st_.setdefault('k', 0)
            z = slice(k, k + len(cnd))
            st_['k'] = k + len(cnd)
            g = gl[z, :cnd.shape[-1]]
            xk = None
            if x0k is not None:
                n = x0k.shape[-1]
                xk = torch.stack([(x0k[:, 0] * sdM[0] - g[:, :n]) / self.dr_sd[0], x0k[:, 1] * sdM[1] / self.dr_sd[1]], 1)
            d, dk, _ = DR.sample_dr(self.dr, cnd, cs, self.dr_sd, g, x, steps, xk)
            return d, dk
        old = R.sample_x
        R.sample_x, B2.cond2 = samp, cond
        try:
            super(BASE, self).df2(h0n, h1n, hk, A, ts, y)
        finally:
            R.sample_x, B2.cond2 = old, c2
        assert st_['k'] == B


def main(col, grps):
    G16.Re16 = Re19                     # b16_gen.main installs R.Re = Re16 (looked up at call time)
    G16.main(col, grps)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2].split(','))
