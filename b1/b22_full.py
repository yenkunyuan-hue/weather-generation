"""B22 section 5 (inference only) for C24s-u / C24s-uL / F-eL / CU / CUw / FU / NU (+ F-e, C24s-e for texture b):
  o1          skeleton O-1d, 2019-2025 x 8 -> b1/out/b22/gen/SK_O1_COL_{hold,eval}.npz
  full TEX    R-tail as is (b16_gen, same random numbers as B16) -> b1/out/b22/gen/FULL_B22-COL-TEX_s0_GROUP.npz
              TEX a: existing A6 + existing DF3;  b1000: B21's A_r line at step 1000;  bP: AR+ (b1/out/b22/ar/AR-A@P.pt, AR-D@P.pt)
  rm1 TEX     R-m1's month-block rule (b18_gen.R18, 50 tries per block) with the column and texture TEX -> b1/out/b22/gen/RM1_COL-TEX_s0_GROUP.npz
python -m b1.b22_full COL MODE [TEX] [GROUPS]"""
import json
import os
import sys
import time

os.environ.setdefault('B16_BD', 'b1/out/b22')

import numpy as np                 # noqa: E402
import torch                       # noqa: E402

import b1.b16_lib as L16           # noqa: E402
import b1.b22_lib as U             # noqa: E402
from b1.prep import OUT            # noqa: E402

GD = f'{OUT}/b22/smk/gen' if os.environ.get('B22_SMOKE') else f'{OUT}/b22/gen'
ARD = {'b1000': (f'{OUT}/b21/ar', '1000'), 'bP': (f'{OUT}/b22/ar', 'P')}


def o1(col):
    import b1.b22_trend as TR
    os.makedirs(GD, exist_ok=True)
    for g in ('hold', 'eval'):
        f = f'{GD}/SK_O1_{col}_{g}.npz'
        if os.path.exists(f):
            continue
        R = TR.skel22(col, g, 8, False)
        np.savez(f, V3=R['V3'], c3=R['c3'], dead=R['dead'], years=np.array(R['years']), nsamp=8,
                 ndays=np.array([q['ndays'] for q in R['rep'][::8]]), csdead=R['csdead'], unc3=U.STAT['uncon'][3], unc4=U.STAT['uncon'][4],
                 contra=U.STAT['contra'])
        print(col, 'o1', g, 'dead/row', R['dead'].sum(1).mean(), 'stat', U.STAT, flush=True)


def df2_dr(self, h0n, h1n, hk, A, ts, y, ARN, base_df2):
    """B19's DR df2 (f on the known 3-h prefix, held hours converted to r) with the A_r channel normalisation ARN."""
    import b1.b19_dr as DR
    import b1.b2_df as B2
    import b1.b15r_gen as R
    X3 = ts.hk[3][..., 0]
    know = hk // 3
    h0 = max(h0n // 144 - 1, 0) * 144
    f = torch.tensor(DR.interp_means(X3[:, :know].double().cpu().numpy(), 3, 'cubic'), dtype=torch.float32, device='cuda')[:, h0:hk]
    self.fneg = getattr(self, 'fneg', 0) + int((f[:, max(h0n - h0, 0):h1n - h0] < 0).sum())
    V3r = X3[:, h0 // 3:know].repeat_interleave(3, 1)
    gl = DR.gline(f, V3r)
    sdM = self.M.sd
    st_ = {}
    c2 = B2.cond2

    def cond(sl, a6, cs):
        c = c2(sl, ARN, cs)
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
        base_df2(self, h0n, h1n, hk, A, ts, y)
    finally:
        R.sample_x, B2.cond2 = old, c2


def prepare(col, tex):
    """hooks for column col and texture tex; -> class factory make(base_cls)."""
    import b1.b15r_gen as R
    import b1.b20_gen as BG
    ck = U.install(col)
    BG.patch_mods(R.G13, ck)
    sc = R.set_c3

    def set_c3(ts, c3=None):
        out = sc(ts, c3)
        A = sys._getframe(1).f_locals.get('A')
        if isinstance(A, dict) and 'cs12' in A:
            ts.b20cs = {12: A['cs12'], 6: A['cs6']}
        return out
    R.set_c3 = set_c3
    ARN = dpath = None
    if tex != 'a':
        import b1.b19_dr as DR
        import b1.b21_ar as AR
        AR.AD, step = ARD[tex]
        ARN = torch.load(f'{AR.AD}/AR-A@{step}.pt', weights_only=False)['ARN']
        dpath = f'{AR.AD}/AR-D@{step}.pt'
        mk = R.G13.make_gen

        def make_gen(*a, **k):
            G = mk(*a, **k)
            AR.install_amp(G, step, prefix=lambda i: 2 * i + 2 + 8)
            return G
        R.G13.make_gen = make_gen

    def make(base):
        class X(base):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                N, H = self.N, R.H
                for key, n, lv in (('cs12', 12, 'W3'), ('cs6', 6, 'W4')):
                    self.A[key] = torch.zeros(N, H // n, device='cuda')
                    self.A0[key] = self.A[key].clone()
                    self.U[key], self.LV[key] = n, lv
                if dpath:
                    self.dr, ckd = DR.load_dr(dpath)
                    self.dr_sd = ckd['sd']

            def df2(self, h0n, h1n, hk, A, ts, y):
                if dpath is None:
                    return super().df2(h0n, h1n, hk, A, ts, y)
                return df2_dr(self, h0n, h1n, hk, A, ts, y, ARN, base.df2)
        return X
    return make


def full(col, tex, grps):
    name = f'B22-{col}-{tex}'
    if name not in L16.LOWER:
        L16.LOWER.append(name)
    import b1.b16_gen as G16
    make = prepare(col, tex)
    G16.Re16 = make(G16.Re16)
    G16.main(name, grps)
    import b1.b20_gen as BG
    os.makedirs(GD, exist_ok=True)
    json.dump(dict(col=col, tex=tex, csdead=BG.STAT['csdead'], **{k: v for k, v in U.STAT.items()}), open(f'{GD}/FULL_{name}_stat.json', 'w'))
    print(col, tex, 'full', grps, 'stat', U.STAT, 'csdead', BG.STAT['csdead'], flush=True)


def rm1(col, tex, grps):
    import b1.b18_gen as B18
    from b1.b15s_gen import groups
    make = prepare(col, tex)
    Xc = make(B18.R18)
    os.makedirs(GD, exist_ok=True)
    path = lambda g: f'{GD}/RM1_{col}-{tex}_s0_{g}'
    for g in grps:
        if os.path.exists(f'{path(g)}.json'):
            continue
        t0 = time.time()
        yy, ns = groups(g)
        if os.environ.get('B22_SMOKE'):
            yy, ns, B18.TRYMAX = yy[:1], 2, 2
        torch.manual_seed(7)
        K = Xc('R-m1', 0, yy, ns, 7).run()
        B18.save(K, path(g), yy, ns, slice(0, len(yy) * ns), dict(col=col, tex=tex, rule='R-m1', group=g, years=yy, nsamp=ns,
                                                                 sec_total=time.time() - t0, b=K.bb, ustat={k: v for k, v in U.STAT.items()}))
        print(col, tex, 'rm1', g, f'{time.time() - t0:.0f}s', U.STAT, flush=True)


if __name__ == '__main__':
    c, mode = sys.argv[1], sys.argv[2]
    tex = sys.argv[3] if len(sys.argv) > 3 else 'a'
    gr = sys.argv[4].split(',') if len(sys.argv) > 4 else ['hold', 'eval', 'train']
    if mode == 'o1':
        o1(c)
    elif mode == 'full':
        full(c, tex, gr)
    elif mode == 'rm1':
        rm1(c, tex, gr)
    elif mode == 'chain':                         # o1 + every texture in sequence, one process each
        import subprocess
        for a in [['o1']] + [['full', t, ','.join(gr)] for t in tex.split(',')]:
            r = subprocess.run([sys.executable, '-m', 'b1.b22_full', c, *a])
            print('task', c, a, 'exit', r.returncode, flush=True)
