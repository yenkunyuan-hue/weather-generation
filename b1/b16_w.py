"""B16 W-rho: W3 / W4 / W5 of the K lower chain fine-tuned (each from its own checkpoint; A6 and solar K untouched, user 2026-12-17) with
their token CE + lambda L_bd on sampled 3-h means.
Sampled side: rows of pool tr (O-1d: real daily means and generated states of training years), one 6-d segment per step, W3 -> W4 -> W5 in
the generator's order with its state mask and G-tilt weights; categorical draws by Gumbel straight-through; gradient through all later tokens.
L_bd: steps of neighbouring 3-h means, classes 3 h / 6 h / noon / midnight, against the real training years at the same time of year (+- 6 d).
New input (zero-initialised): means of the two neighbouring parents.
python -m b1.b16_w RHO      -> b1/out/b16/m/W-{RHO}.pt, W-{RHO}@500.pt, W-{RHO}.json"""
import copy
import inspect
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import b1.b13_train as T
from b1.b16_bd import Lam, cls_t, gnorm, l_bd, step
from b1.b16_lib import KD, MD
from b1.b3core import LI
from b1.b6core import WT
from b1.core import NB, SPL, children, n_of

dev = 'cuda'
SM = bool(os.environ.get('B16_SMOKE'))
STEPS, EVERY, LR, BG = (6, 3, 3e-5, 4) if SM else (2000, 250, 3e-5, 64)
NCE = 64 if SM else 256
WS3 = ('W3', 'W4', 'W5')


class NbLow(T.SiteLow):
    """SiteLow + a zero-initialised linear input: (mean - 5) / 3 of the previous and the next parent."""

    def __init__(self, nsite, **k):
        super().__init__(nsite, **k)
        self.nb = nn.Linear(2, self.ln.normalized_shape[0], bias=False)
        nn.init.zeros_(self.nb.weight)
        self.register_buffer('sl', torch.zeros(len(LI)))

    def trunk(self, x, role, mask, cond, typ):
        s = self.site if self.site is not None else self.site0.expand(x.shape[0])
        h = self.inp(x) + self.role(role)[None]
        p, sl = x[:, 1, 0], self.sl[typ] / 3
        z = torch.stack([p - x[:, 0, 4] * sl, p + x[:, 0, 18] * sl], -1) * (sl > 0)[:, None]        # query slots 4, 18: (p - pL) / sl, (pR - p) / sl
        h = torch.cat([h[:, :1] + self.nb(z)[:, None], h[:, 1:]], 1)
        c = F.silu(self.cin(cond) + self.e_type(typ) + self.e_site(s))
        for blk in self.blocks:
            h = blk(h, c, mask)
        return self.ln(h[:, 0])


def nb_from(sd, nsite, site0):
    from b1.b6core import site_stats
    n = NbLow(nsite, **T.SIZE['low'][T.COLS['K']['size']]).to(dev)
    miss = n.load_state_dict(sd, strict=False)
    assert set(miss.missing_keys) <= {'nb.weight', 'sl'} and not miss.unexpected_keys, miss
    if 'sl' not in sd:
        st = site_stats()
        for t, s in WT.items():
            n.sl[LI[t]] = st['sig_l'][str(SPL[s][1])]
    n.site0.fill_(site0)
    return n


def start():
    o = {}
    for t in WS3:
        ck = torch.load(T.tag('K', 'low', 'K', 0) + f'_{t}.pt', map_location=dev, weights_only=False)
        o[t] = nb_from(ck['net'], ck['nsite'], ck['site0'])
    return nn.ModuleDict(o)


def load_w(col):
    ck = torch.load(f'{MD}/{col}.pt', map_location=dev, weights_only=False)
    return {t: nb_from(ck[t], ck['nsite'], ck['site0']).eval() for t in WS3}


class Samp:
    """differentiable lower pass over one 6-d segment."""

    def __init__(self, nets, name, seed):
        import b1.b15s_gen as S
        import b1.b6core as B6
        import b1.b9_gen as B9
        if not getattr(B6, '_m_t_grad', False):                       # once per process (the patched function has no source file)
            src = inspect.getsource(B6.m_t)
            assert src.count('with torch.no_grad():') == 1
            exec(src.replace('with torch.no_grad():', 'if True:'), B6.__dict__)
            B6._m_t_grad = True                                        # M's mu, sigma with gradient to the parent values (M itself is frozen)
        self.S, self.B9 = S, B9
        Z = torch.load(f'{KD}/{name}.pt', map_location='cpu', weights_only=False)
        self.Z, ys = Z, Z['ys']
        self.K = S.Blocks('s0b-A', 0, ys, 1, 7)
        for p in self.K.G.M.parameters():
            p.requires_grad_(False)
        assert self.K.G.slow == 't'
        self.yr = torch.tensor([ys.index(y) for y in Z['years']])
        Y_ = S.GEN.all_years()
        self.real3 = torch.tensor(np.stack([Y_[y]['h'][3]['V'][:2928] for y in ys]), dtype=torch.float32, device=dev)
        sl = [S.slim(Y_[y]) for y in ys]
        t = lambda k: torch.tensor(np.stack([s[k] for s in sl]), dtype=torch.float32, device=dev)
        self.m6, self.s6, self.sk6 = t('m6'), t('s6'), t('sk6')
        from b1.b15core import g6
        self.g = torch.tensor(np.stack([g6(s['m6']) for s in sl]), dtype=torch.float32, device=dev)
        self.nets = nets
        self.gen = torch.Generator(device=dev).manual_seed(seed)
        self.cpu = torch.Generator().manual_seed(seed)

    def gumbel(self, lg):
        """argmax of logits + Gumbel noise (= categorical draw), soft weights at temperature 1."""
        u = torch.rand(lg.shape, device=dev, generator=self.gen, dtype=torch.float64).clamp(1e-12, 1 - 1e-12)
        y = lg - torch.log(-torch.log(u))
        return y.argmax(-1), torch.softmax(y, -1)

    def split(self, G, s, i):
        from b1.b6core import m_t
        ts, typ = G.ts, f'W{s}'
        kp = SPL[s][1]
        (ka, ia), (kb, ib) = children(s, i)
        ii = torch.full((G.B,), i, device=dev)
        mu, ls, p, _, _ = m_t(G.M, ts, kp, G.bb, ii, G.sst)
        mu, sg, pd = mu.double(), ls.double().exp(), p.double()
        x, role, mk, cd = self.B9.build9(ts, typ, G.bb, ii, G.M, G.sst, None, G.a6s)
        net = self.nets[typ]
        hq = net.trunk(x, role, mk, cd, torch.full((G.B,), LI[typ], device=dev))
        lpc = torch.log_softmax(net.head_c(hq), -1).double()

        def kids(z):
            e = (lambda u: u[:, None]) if z.dim() > 1 else (lambda u: u)
            f = torch.sigmoid(e(mu) + e(sg) * z.double())
            f = torch.where(e(pd) > 0, f, torch.full_like(f, .5))
            return 2 * e(pd) * f, 2 * e(pd) * (1 - f), f
        left = ts.hk[ka][:, ia - 1, 0].clone() if ia > 0 else None
        right = ts.hk[kp][:, i + 1, 0].clone() if i + 1 < n_of(kp, G.H) else None
        mid = G.mid[typ]
        with torch.no_grad():                                          # the generator's state mask
            ag, bg, _ = kids(mid.reshape(-1)[None].expand(G.B, -1))
            a_, b_ = ag.float(), bg.float()
            if s == 3:
                pp = 2 * pd[:, None]
                sib = lambda v: (pp.float() - v).clamp_min(0)
                viol = G.exact2_viol(ia, a_, left.float() if left is not None else a_.mean(1), sib, None) \
                    + G.exact2_viol(ib, b_, None, sib, right.float() if right is not None else b_.mean(1))
            elif s == 4:
                lA = left[:, None].expand_as(a_).float() if left is not None else a_
                rB = right[:, None].expand_as(b_).float() if right is not None else b_
                viol = G.exact_viol(s, ka, ia, a_, lA, b_) + G.exact_viol(s, kb, ib, b_, a_, rB)
            else:
                viol = G.child_viol(s, ka, ia, a_) + G.child_viol(s, kb, ib, b_)
            if s < 5:
                viol = viol.masked_fill(~G.scal3[:, min(ia * (ka // 3), ts.c3.shape[1] - 1)][:, None], 0.)
            bad = viol > 0
            none = bad.all(1)
            viol = viol.view(G.B, NB, NB)
            bad = bad.view(G.B, NB, NB)
        NI = -1e30

        def pick(lg, bad, v):
            """draw among the allowed tokens; rows without any: least violation, no gradient."""
            no = bad.all(-1)
            k, y = self.gumbel(torch.where(no[:, None], torch.zeros_like(lg), lg.masked_fill(bad, NI)))
            return torch.where(no, v.argmin(-1), k), y * (~no)[:, None]
        if s == 5:
            lf = torch.log_softmax(net.head_f(hq[:, None] + net.e_c.weight[None]), -1).double()
            a, b, _ = kids(mid.reshape(-1)[None].expand(G.B, -1))
            lg = (lpc[:, :, None] + lf).reshape(G.B, -1)
            lw = G.low_logw(s, a, b, left, right, ka)
            k, y = pick(lg + lw if lw is not None else lg, bad.view(G.B, -1), viol.view(G.B, -1))
            soft = (y * mid.reshape(-1)[None].double()).sum(-1)
            z = mid.reshape(-1)[k].double()
        else:
            zm = mid[:, NB // 2][None].expand(G.B, -1)
            a, b, _ = kids(zm)
            lw = G.low_logw(s, a, b, left, right, ka)
            c, yc = pick(lpc + lw if lw is not None else lpc, bad.all(-1), viol.min(-1).values)
            lf = torch.log_softmax(net.fine(hq, c), -1).double()
            f, yf = pick(lf, bad[G.bb, c], viol[G.bb, c])
            soft = (yc * zm.double()).sum(-1) + (yf * mid[c].double()).sum(-1)
            z = mid[c, f].double()
        z = z + soft - soft.detach()
        a, b, f_ = (q.float() for q in kids(z))
        ts.hk[ka][:, ia, 0] = a
        ts.hk[kb][:, ib, 0] = b
        d = (f_ - .5).abs()
        ts.hk[ka][:, ia, 3] = d
        ts.hk[kb][:, ib, 3] = d
        return none

    def run(self, rows, j):
        """rows of the pool, segment j -> 3-h means (B, 49): the one before the segment and its 48."""
        G, ts, y = self.K.setup(self.yr[rows].to(dev))
        for K in self.Z['hk']:
            ts.hk[K] = self.Z['hk'][K][rows].to(dev).clone()
        self.S.set_c3(ts, self.Z['c3'][rows].to(dev))
        st = self.K.st
        ts.A6 = self.Z['A6'][rows].to(dev)
        ts.m6raw, ts.s6raw, ts.g = self.m6[y], self.s6[y], self.g[y]
        ts.SS = 6 * ts.s6raw ** 2
        ts.given = torch.stack([(self.s6[y] - st.g_mu[0]) / st.g_sd[0], (self.sk6[y] - st.g_mu[1]) / st.g_sd[1]], -1).float()
        dm = ts.hk[24][..., 0]                                          # run lengths above / below the climatological median (as b15r_gen.attempt)
        sn = torch.where(dm > self.K.med[y], 1., -1.)
        rn, c = torch.zeros_like(dm), torch.zeros(len(dm), device=dev)
        for k in range(dm.shape[1]):
            c = torch.where((torch.sign(c) == sn[:, k]) & (k > 0), c + sn[:, k], sn[:, k])
            rn[:, k] = c
        ts.run = rn.clamp(-30, 30) / 10
        for K in (12, 6, 3):                                           # the segment is drawn again
            a, e = j * 144 // K, (j + 1) * 144 // K
            ts.hk[K][:, a:e, 0] = 0.
            ts.hk[K][:, a:e, 3] = 0.
        dead = 0
        own = {v.untyped_storage().data_ptr() for v in ts.hk.values()}   # the chain is written in place: the graph keeps copies of what it saved from it
        keep = lambda v: v.clone() if v.untyped_storage().data_ptr() in own else v
        with torch.autograd.graph.saved_tensors_hooks(keep, lambda v: v):
            for s in (3, 4, 5):
                kp = SPL[s][1]
                for i in range(j * 144 // kp, (j + 1) * 144 // kp):
                    G.cur_blk, G.cur = min(j // 5, 11), (j, i if s == 5 else None)
                    dead += int(self.split(G, s, i).sum())
        V3 = ts.hk[3][:, j * 48 - 1:(j + 1) * 48, 0]
        assert float((V3[:, 1:].detach().reshape(-1, 6, 8).mean(-1) - self.Z['hk'][24][rows][:, 6 * j:6 * j + 6, 0].to(dev)).abs().max()) < 1e-2
        return V3, dead

    def bd(self, V3, j):
        h = torch.arange(j * 48, (j + 1) * 48, device=dev) * 3
        k = cls_t(h)
        R, KR = [], []
        for q in [q for q in (j - 1, j, j + 1) if 1 <= q <= 60]:        # segment 0 has no 3-h mean before it
            R.append(self.real3[:, q * 48 - 1:(q + 1) * 48].diff(dim=1)), KR.append(k[None].expand(len(self.real3), -1))
        return V3.diff(dim=1).reshape(-1), k[None].expand(len(V3), -1).reshape(-1), torch.cat(R).reshape(-1), torch.cat(KR).reshape(-1)


def main(rho):
    name = f'W-{rho}'
    if os.path.exists(f'{MD}/{name}.pt'):
        return
    os.makedirs(MD, exist_ok=True)
    t0 = time.time()
    torch.manual_seed(0)
    nets = start()
    Tr, Ho = T.LowData(['Kasso'], [0], 'tr'), T.LowData(['Kasso'], [0], 'ho')
    P = Samp(nets, 'tr', 11)
    ps = [p for p in nets.parameters()]
    Ph = Samp(nets, 'ho', 12)
    HS = [7, 33] if SM else [3, 10, 17, 24, 31, 38, 45, 52]

    def ev():
        nets.eval()
        m = [T.low_full(nets[t], Ho, t) for t in WS3]
        nets.eval()                                                     # low_full switches to train mode
        Ph.gen.manual_seed(99)
        A = []
        with torch.no_grad():
            for j in HS:
                V3, _ = Ph.run(torch.arange(len(Ph.yr)), j)
                A.append(Ph.bd(V3, j))
        b, r = l_bd(*(torch.cat([a[k] for a in A]) for k in range(4)), range(1, 5))
        return dict(main=float(np.mean(m)), types=m, bd=float(b), ratio=r)
    opt = torch.optim.AdamW(ps, lr=LR, weight_decay=.01)
    gen = torch.Generator(device=dev).manual_seed(1)
    lam = Lam(rho)
    log = [dict(step=0, **ev())]
    print(name, log[0], f'{time.time() - t0:.0f}s', flush=True)
    pack = lambda: dict({t: {k: v.detach().cpu().clone() for k, v in nets[t].state_dict().items()} for t in WS3}, nsite=nets['W3'].e_site.weight.shape[0],
                        site0=int(nets['W3'].site0))
    keep = {0: pack()}
    for it in range(1, STEPS + 1):
        nets.train()
        lm = 0.
        for t in WS3:
            a, b, _ = T.low_ce(nets[t], Tr, t, NCE, gen, True)
            lm = lm + (a + b) / 3
        gm, nm = gnorm(lm, ps)
        nets.eval()
        rows, j = torch.randint(0, len(P.yr), (BG,), generator=P.cpu), int(torch.randint(1, 59, (1,), generator=P.cpu))
        V3, dead = P.run(rows, j)
        lb, _ = l_bd(*P.bd(V3, j), range(1, 5))
        ga, na = gnorm(lb, ps)
        step(opt, ps, gm, ga, lam(nm, na))
        if it % 50 == 0 or it < 4:
            print(name, it, f'{time.time() - t0:.0f}s CE {float(lm):.4f} bd {float(lb):.3f} |g| {float(nm):.3g} {float(na):.3g} lam {lam.value():.3g} dead {dead}',
                  f'{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB', flush=True)
        if it % EVERY == 0:
            log.append(dict(step=it, sec=time.time() - t0, lam=lam.value(), **ev()))
            print(name, log[-1], flush=True)
            keep[it] = pack()
            if it == 500:
                torch.save(keep[it], f'{MD}/{name}@500.pt')
    L = lam.value()
    best = min(log, key=lambda r: r['main'] + L * r['bd'])
    torch.save(keep[best['step']], f'{MD}/{name}.pt')
    json.dump(dict(rho=rho, lam=L, best=best, start=log[0], dmain=best['main'] / log[0]['main'] - 1, log=log, sec=time.time() - t0), open(f'{MD}/{name}.json', 'w'), indent=1)
    print(name, 'best', best, 'CE change', best['main'] / log[0]['main'] - 1, flush=True)


if __name__ == '__main__':
    for r_ in sys.argv[1].split(','):
        main(r_)
