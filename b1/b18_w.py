"""B18 V-W-rho (V-G later): the low network's W3 / W4 / W5 / A6 snapshots of the K chain (S1's) fine-tuned with
L = CE + lam L_day, lam = rho |grad CE| / |grad L_day| (EMA, detached).
Generated side (B17 sampler, Gumbel straight-through): one 6-d segment of pool rows, W3 -> W4 -> W5 with the generator's state mask and
G-tilt weights, then A6 of the segment's 6-h windows (straight-through as well). Half the rows from trR (real daily means and real states),
half from trF (free daily means, sampled states) - B17's pools. Rows with a dead end in the window are left out (counted).
Per day: c1 = mean_2 (m12 - m24)^2, c2 = mean_4 (m6 - its m12)^2, c3 = mean_8 (m3 - its m6)^2,
         c4' = mean over the 4 windows of A6^2 * mean of the window's two 3-h means squared (user 2026-12-17);
real side: the batch's real training-year windows (segments j-1, j, j+1 of the pool's years), c1..c4 exact from the real hours.
Strata: daily-mean tertiles (cut points from the real side of the batch). Each part, each stratum:
  shape = mean over K = min(n_g, n_r, 64) levels |quantile log(c + eps) gen - real|; centre = |log mean gen - log mean real|
  (mean instead of the sum: the two sides have different numbers of days).
L_day = sum over parts and strata of shape + centre.
python -m b1.b18_w V-W-0.3 | V-W-1     -> b1/out/b18/m/COL.pt, COL@500.pt, COL@2000.pt, COL.json, COL_log.json"""
import json
import os
import sys
import time

os.environ.setdefault('B16_BD', 'b1/out/b18')                    # weights / generation in b1/out/b18; B17's pools read from b1/out/b17/skel

import numpy as np            # noqa: E402
import torch                  # noqa: E402

import b1.b13_train as T      # noqa: E402
import b1.b16_w as W16        # noqa: E402
import b1.b17_w as W17        # noqa: E402
from b1.b16_bd import Lam, gnorm   # noqa: E402
from b1.b3core import LI      # noqa: E402
from b1.prep import OUT       # noqa: E402

dev = 'cuda'
SM = bool(os.environ.get('B18_SMOKE'))
MD = f'{OUT}/b18/m' + ('/smk' if SM else '')
STEPS, EVERY, LR, BG = (6, 3, 3e-5, 8) if SM else (2000, 250, 3e-5, 64)
NCE = 64 if SM else 256
TY = ('W3', 'W4', 'W5', 'A6')
EPS = 1e-3
SPEC = {'V-W-0.3': .3, 'V-W-1': 1.}
START = None                                                      # V-G: its own start (b18_g)
HOOK = dict(ce_on=lambda: None, ce_off=lambda: None)


def math_attn():
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        return sdpa_kernel(SDPBackend.MATH)
    except ImportError:
        return torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True)


def start():
    o = W16.start()
    ck = torch.load(T.tag('K', 'low', 'K', 0) + '_A6.pt', map_location=dev, weights_only=False)
    o['A6'] = W16.nb_from(ck['net'], ck['nsite'], ck['site0'])
    return o


class Samp(W17.Samp):
    def __init__(self, nets, name, seed):
        super().__init__(nets, name, seed)
        Y_ = self.S.GEN.all_years()
        ys = self.Z['ys']
        self.realv = torch.tensor(np.stack([np.pad(Y_[y]['v'][:8784], (0, max(0, 8784 - len(Y_[y]['v'])))) for y in ys]), dtype=torch.float64, device=dev)

    def a6(self, G, i):
        from b1.b9_low import build9
        ts = G.ts
        ii = torch.full((G.B,), i, device=dev)
        x, role, mk, cd = build9(ts, 'A6', G.bb, ii, G.M, G.sst, None, G.a6s)
        net = self.nets['A6']
        with math_attn():                                              # A6 has 37 tokens: the memory-efficient kernel's backward refuses the mask
            hq = net.trunk(x, role, mk, cd, torch.full((G.B,), LI['A6'], device=dev))
        c, yc = self.gumbel(torch.log_softmax(net.head_c(hq), -1).double())
        f, yf = self.gumbel(torch.log_softmax(net.fine(hq, c), -1).double())
        mid = G.mid['A6'].to(dev).double()
        soft = (yc * mid[:, mid.shape[1] // 2][None]).sum(-1) + (yf * mid[c]).sum(-1)
        z = mid[c, f] + soft - soft.detach()
        ts.A6[:, i] = z.float()

    def run(self, rows, j):
        """-> per-day parts (B, 6, 4) with gradient, daily means (B, 6), dead (B,)."""
        self._dead = torch.zeros(len(rows), dtype=torch.bool, device=dev)
        G = self.K.G
        own = None
        V3, _ = W16.Samp.run(self, rows, j)
        ts = G.ts
        keep = lambda v: v.clone()
        with torch.autograd.graph.saved_tensors_hooks(keep, lambda v: v):
            for i in range(j * 24, (j + 1) * 24):
                G.cur = (j, None)
                self.a6(G, i)
        B = len(rows)
        m24 = ts.hk[24][:, 6 * j:6 * j + 6, 0].double()
        m12 = ts.hk[12][:, 12 * j:12 * j + 12, 0].double().view(B, 6, 2)
        m6 = ts.hk[6][:, 24 * j:24 * j + 24, 0].double().view(B, 6, 4)
        m3 = ts.hk[3][:, 48 * j:48 * j + 48, 0].double().view(B, 6, 8)
        a6 = ts.A6[:, 24 * j:24 * j + 24].double().view(B, 6, 4)
        c1 = ((m12 - m24[..., None]) ** 2).mean(-1)
        c2 = ((m6 - m12.repeat_interleave(2, -1)) ** 2).mean(-1)
        c3 = ((m3 - m6.repeat_interleave(2, -1)) ** 2).mean(-1)
        c4 = (a6 ** 2 * (m3.view(B, 6, 4, 2) ** 2).mean(-1)).mean(-1)
        return torch.stack([c1, c2, c3, c4], -1), m24, self._dead.clone()

    def real_parts(self, j):
        out, dm = [], []
        for q in (j - 1, j, j + 1):
            if not 0 <= q <= 60:
                continue
            v = self.realv[:, q * 144:(q + 1) * 144].view(-1, 6, 24)
            m24 = v.mean(-1)
            m12, m6, m3 = (v.view(-1, 6, n, 24 // n).mean(-1) for n in (2, 4, 8))
            c1 = ((m12 - m24[..., None]) ** 2).mean(-1)
            c2 = ((m6 - m12.repeat_interleave(2, -1)) ** 2).mean(-1)
            c3 = ((m3 - m6.repeat_interleave(2, -1)) ** 2).mean(-1)
            c4 = ((v - m3.repeat_interleave(3, -1)) ** 2).mean(-1)
            ok = m24 > 0
            out.append(torch.stack([c1, c2, c3, c4], -1)[ok]), dm.append(m24[ok])
        return torch.cat(out), torch.cat(dm)


def qgap(g, r):
    K = min(len(g), len(r), 64)
    if K < 2:
        return g.sum() * 0.
    q = (torch.arange(K, device=g.device, dtype=g.dtype) + .5) / K
    return (torch.quantile(g, q) - torch.quantile(r.to(g.dtype), q).detach()).abs().mean()


def l_day(Cg, dg, Cr, dr):
    """Cg (n, 4) generated parts per day, dg (n,) daily means; Cr, dr real. -> L_day, per-part centre ratio (gen / real)."""
    cut = torch.quantile(dr, torch.tensor([1 / 3, 2 / 3], device=dr.device, dtype=dr.dtype))
    sg, sr = torch.bucketize(dg.detach(), cut), torch.bucketize(dr, cut)
    L, ratio = 0., []
    for k in range(4):
        for s in range(3):
            a, b = Cg[sg == s, k], Cr[sr == s, k]
            if len(a) < 2 or len(b) < 2:
                continue
            L = L + qgap(torch.log(a + EPS), torch.log(b + EPS)) + (torch.log(a.mean() + EPS) - torch.log(b.mean() + EPS).detach()).abs()
        ratio.append(float(Cg[:, k].mean().detach() / Cr[:, k].mean()))
    return L, ratio


def main(col):
    rho = SPEC[col]
    if os.path.exists(f'{MD}/{col}.json'):
        return
    os.makedirs(MD, exist_ok=True)
    t0 = time.time()
    torch.manual_seed(0)
    nets = (START or start)()
    for n in nets.values():
        n.nb.weight.requires_grad_(False)
    ps = [p for t in TY for p in nets[t].parameters() if p.requires_grad]
    Tr, Ho = T.LowData(['Kasso'], [0], 'tr'), T.LowData(['Kasso'], [0], 'ho')
    B17 = '../../b17/skel/'                                           # relative to b16_lib.KD = b1/out/b18/skel
    P, Pf, Ph = Samp(nets, B17 + 'trR', 11), Samp(nets, B17 + 'trF', 13), Samp(nets, B17 + 'hoR', 12)
    HS = [7, 33] if SM else [3, 10, 17, 24, 31, 38, 45, 52]

    def ev():
        for n in nets.values():
            n.eval()
        m = [T.low_full(nets[t], Ho, t) for t in TY]
        for n in nets.values():
            n.eval()
        Ph.gen.manual_seed(99)
        acc, rat, dead = [], [], []
        with torch.no_grad():
            for j in HS:
                C, d, dd = Ph.run(torch.arange(len(Ph.yr)), j)
                Cr, dr = Ph.real_parts(j)
                L, r = l_day(C[~dd].reshape(-1, 4), d[~dd].reshape(-1), Cr, dr)
                acc.append(float(L)), rat.append(r), dead.append(float(dd.float().mean()))
        return dict(ce=float(np.mean(m)), types=m, day=float(np.mean(acc)), ratio=np.mean(rat, 0).tolist(), dead=float(np.mean(dead)))
    opt = torch.optim.AdamW(ps, lr=LR, weight_decay=.01)
    gen = torch.Generator(device=dev).manual_seed(1)
    lam = Lam(rho)
    log = [dict(step=0, **ev())]
    print(col, log[0], f'{time.time() - t0:.0f}s', flush=True)
    pack = lambda: dict({t: {k: v.detach().cpu().clone() for k, v in nets[t].state_dict().items()} for t in TY}, nsite=nets['W3'].e_site.weight.shape[0],
                        site0=int(nets['W3'].site0))
    keep = {0: pack()}
    ndead, nwin = 0., 0
    for it in range(1, STEPS + 1):
        for t in TY:
            nets[t].train()
        lm = 0.
        HOOK['ce_on']()
        for t in TY:
            a, b, _ = T.low_ce(nets[t], Tr, t, NCE, gen, True)
            lm = lm + (a + b) / len(TY)
        HOOK['ce_off']()
        gm, nm = gnorm(lm, ps)
        for n in nets.values():
            n.eval()
        j = int(torch.randint(1, 59, (1,), generator=P.cpu))
        ra, rb = torch.randint(0, len(P.yr), (BG // 2,), generator=P.cpu), torch.randint(0, len(Pf.yr), (BG // 2,), generator=P.cpu)
        Ca, da, xa = P.run(ra, j)
        Cb, db, xb = Pf.run(rb, j)
        C, d, dd = torch.cat([Ca, Cb]), torch.cat([da, db]), torch.cat([xa, xb])
        Cr, dr = P.real_parts(j)
        L, rat = l_day(C[~dd].reshape(-1, 4), d[~dd].reshape(-1), Cr, dr)
        ndead, nwin = ndead + float(dd.float().mean()), nwin + 1
        ga, na = gnorm(L, ps)
        lv = lam(nm, na)
        for p, x, y in zip(ps, gm, ga):
            p.grad = x + lv * y
        torch.nn.utils.clip_grad_norm_(ps, 1.)
        opt.step()
        if it % 50 == 0 or it < 4:
            print(col, it, f'{time.time() - t0:.0f}s CE {float(lm):.4f} day {float(L):.3f} ratio', [round(x, 3) for x in rat], f'lam {lv:.3g} dead {float(dd.float().mean()):.3f}',
                  f'{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB', flush=True)
        if it % EVERY == 0:
            log.append(dict(step=it, sec=time.time() - t0, lam=lam.value(), dead_share=ndead / nwin, **ev()))
            print(col, log[-1], flush=True)
            keep[it] = pack()
            json.dump(log, open(f'{MD}/{col}_log.json', 'w'), indent=1)
            if it in (500, STEPS) or (SM and it == STEPS):
                torch.save(keep[it], f'{MD}/{col}@{500 if it == 500 or SM else 2000}.pt')
    La = lam.value()
    for r in log:
        r['score'] = r['ce'] + La * r['day']
    best = min(log, key=lambda r: r['score'])
    torch.save(keep[best['step']], f'{MD}/{col}.pt')
    json.dump(dict(col=col, rho=rho, lam=La, best=best, start=log[0], dce=best['ce'] / log[0]['ce'] - 1, dead_share=ndead / max(nwin, 1), log=log,
                   sec=time.time() - t0), open(f'{MD}/{col}.json', 'w'), indent=1)
    print(col, 'best', best, 'CE change', best['ce'] / log[0]['ce'] - 1, flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
