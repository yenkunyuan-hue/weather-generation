"""B17: W3 / W4 / W5 of the K lower chain (R-tail's checkpoints) fine-tuned with a loss on the switch pairs only.
Run with B16_BD=b1/out/b17 (b16 modules then read / write b1/out/b17). User 2026-12-17: only the W3 / W4 / W5 snapshots move
(A6 and solar K stay); the B16 zero-initialised neighbour input stays zero and frozen (= no change of the structure).

Sampled side: one 6-d segment of a pool row redrawn W3 -> W4 -> W5 with the generator's state mask and G-tilt weights
(b16_w.Samp: Gumbel straight-through, the sampled child means go on as inputs with gradient). Rows with a dead end in the window
are left out of the loss and counted.
Pools (b1/out/b17/skel): trR / hoR = real daily means AND real 3-h states, all levels outside the window real
(training years 2005-2018 x 15 / holdout 2019-2020 x 16); trF = free daily means (R-tail's upper on the training years' given
quantities: B16's FULL_S1 train samples + 112 new ones with another seed) with states and levels from the state layer / K chain.
Switch pair: neighbouring 3-h means of different state (value < CALM). d_L = CALM - low, d_H = high - CALM, J = d_L + d_H.
Real side: the real 3-h means of the pool's years at segments j-1, j, j+1.
L_sw = L_J + L_dL + L_dH, quantile alignment (K = min(n_gen, n_real, 64) levels q_k, w_k = 1 + 4 q_k^2, e_k = gen - real):
  L_J = mean w (relu(e) + 0.3 relu(-e)), L_dL = mean w |e|, L_dH = mean w |e|; separately for 'same 6 h' and the rest when each
  group has >= 32 pairs on both sides, else pooled.
L_keep = sum over (std of the four 3-h means of each 12-h block, std of the eight of each day) of mean |sorted gen - real quantiles|.
L = CE + lam_sw L_sw + lam_keep L_keep, lam_sw = rho |grad CE| / |grad L_sw|, lam_keep = |grad CE| / |grad L_keep| (EMA, detached).
X1: only W5 learns (W3 / W4 values stop-gradient, their nets frozen); L = CE(W5) + lam mean(J^2) over the switch pairs, lam = |grad CE| / |grad|.
python -m b1.b17_w pool                 -> trR / hoR (from b16's tr / ho pools)
python -m b1.b17_w free                 -> trF (generation of the extra free years + skeletons)
python -m b1.b17_w COL                  COL in X1 X2-0.3 X2-1 X3-0.3 X3-1 -> m/COL.pt, COL@500.pt, COL@2000.pt, COL.json"""
import json
import os
import sys
import time

import numpy as np
import torch

assert os.environ.get('B16_BD'), 'run with B16_BD=b1/out/b17'
import b1.b13_train as T                       # noqa: E402
import b1.b16_w as W16                         # noqa: E402
from b1.b16_bd import Lam, gnorm, qmatch       # noqa: E402
from b1.b16_lib import GD, KD, MD              # noqa: E402
from b1.core import CALM, KINDS, n_of          # noqa: E402
from b1.prep import OUT                        # noqa: E402

dev = 'cuda'
SM = bool(os.environ.get('B17_SMOKE'))
STEPS, EVERY, LR, BG = (6, 3, 3e-5, 8) if SM else (2000, 250, 3e-5, 64)
NCE = 64 if SM else 256
WS3 = W16.WS3
B16KD = f'{OUT}/b16/skel'
SPEC = {'X1': (None, 'tr'), 'X2-0.3': (0.3, 'tr'), 'X2-1': (1., 'tr'), 'X3-0.3': (0.3, 'mix'), 'X3-1': (1., 'mix')}


# ------------------------------------------------------------------ pools
def pool():
    import b1.b15_gen as GEN
    Y_ = GEN.all_years()
    os.makedirs(KD, exist_ok=True)
    for src, dst in (('tr', 'trR'), ('ho', 'hoR')):
        f = f'{KD}/{dst}.pt'
        if os.path.exists(f):
            continue
        Z = torch.load(f'{B16KD}/{src}.pt', map_location='cpu', weights_only=False)
        n3 = Z['c3'].shape[1]
        for K in (3, 6, 12):
            X = Z['hk'][K]
            for r, y in enumerate(Z['years']):
                h = Y_[y]['h'][K]
                a = np.stack([h[k] for k in ('V', 'E', 'Ecs', 'dw', 'dk')], -1)
                X[r] = 0.
                X[r, :len(a)] = torch.tensor(a[:X.shape[1]], dtype=X.dtype)
        for r, y in enumerate(Z['years']):
            v3 = Y_[y]['h'][3]['V'][:Y_[y]['ndays'] * 8]
            Z['c3'][r] = 0.
            Z['c3'][r, :len(v3)] = torch.tensor((v3 < CALM).astype(np.float32))[:n3]
        Z['V3'] = Z['hk'][3][..., 0].clone()
        Z['note'] = 'real daily means, real 3-h states, real levels (B17)'
        tmp = f'{f}.{os.getpid()}.tmp'                              # several jobs may build it at once
        torch.save(Z, tmp)
        os.replace(tmp, f)
        print('pool', dst, len(Z['years']), flush=True)


def free():
    """trF: R-tail on the training years' given quantities (B16 FULL_S1 train + 112 new rows, gseed 9000) -> pseudo years ->
    the O-1d skeleton of the K chain (states from the state layer, W3-W5, solar K) on their daily means."""
    f = f'{KD}/trF.pt'
    if os.path.exists(f):
        return
    import b1.b15_gen as GEN
    import b1.b15r_gen as R
    import b1.b16_gen as G16
    from b1.b2_df import cond2
    from b1.b3core import b3_real
    from b1.core import add_derived, hier_real, knob6
    G13 = GEN.G13
    Y_ = GEN.all_years()
    ys = list(range(2005, 2019))[:2 if SM else 14]
    ns = 2 if SM else 8
    raw = f'{KD}/free_raw.npz'
    if not os.path.exists(raw):
        t0 = time.time()
        R.Re = G16.Re16
        if SM:
            R.TRYMAX = 2
        torch.manual_seed(9000)
        K = G16.Re16('S1', 0, ys, ns, 9000).run()
        np.savez(raw, v=K.A['v'].cpu().numpy(), ghi=K.A['ghi'].cpu().numpy(), years=np.repeat(ys, ns))
        print('free: new R-tail rows', len(ys) * ns, f'{time.time() - t0:.0f}s', flush=True)
    A = np.load(raw)
    B = np.load(f'{OUT}/b15r/gen/FULL_R-tail_s0_train.npz')
    nb = len(B['v']) // len(B['years'])
    if SM:
        B = dict(v=B['v'][:4], ghi=B['ghi'][:4], years=B['years'][:2])
        nb = 2
    v = np.concatenate([A['v'], B['v']])
    g = np.concatenate([A['ghi'], B['ghi']])
    yr = list(A['years']) + [int(y) for y in B['years'] for _ in range(nb)]
    st = G13.data()['D']['st']
    seqs = []
    for k, y in enumerate(yr):
        q = Y_[int(y)]
        H = q['H']
        assert H % 144 == 0 and len(q['cs']) >= H, (y, H, len(q['cs']))
        h, fd = hier_real(v[k, :H].astype(float), g[k, :H].astype(float), q['cs'][:H])
        sg, kn = knob6(v[k, :H].astype(float), g[k, :H].astype(float), q['cs'][:H], H // 144)
        p = dict(q)                                                    # calendar, clear sky etc. of the source year
        p.update(v=v[k, :H].astype(float), ghi=g[k, :H].astype(float), h=h, f=fd, given=sg, knob=kn)
        add_derived(p, st)
        b3_real(p)
        seqs.append(p)
    P, t0 = [], time.time()
    for a in range(0, len(seqs), 105):
        rr = seqs[a:a + 105]
        torch.manual_seed(7 + 700000 + a), np.random.seed(7 + 700000 + a)
        G, M, _ = GEN.batch('K+nb-nk', 0, rr, np.zeros((len(rr), 12)), 7 + 700000 + a, 'O1')
        G.a6()
        GEN.knob_from3(G)
        ts, H = G.ts, 8784
        cs = torch.tensor(np.stack([np.pad(q['cs'][:H], (0, max(0, H - len(q['cs'])))) for q in rr]), dtype=torch.float32, device=dev)
        P.append(dict(cond=cond2(ts, G13.data()['D']['a6'], cs).half().cpu(), cs=cs.cpu(), V3=ts.hk[3][..., 0].cpu(), c3=ts.c3.cpu(), dead=G.mdead_row.cpu(),
                      A6=ts.A6.cpu(), hk={K: ts.hk[K].cpu() for K in KINDS if K > 2}))
        print('free skel', a + len(rr), '/', len(seqs), f'{time.time() - t0:.0f}s dead', G.mdead_row.sum(1).mean().item(), flush=True)
        del G, ts
        torch.cuda.empty_cache()
    cat = lambda k: torch.cat([p[k] for p in P])
    Z = {k: cat(k) for k in P[0] if k != 'hk'}
    Z['hk'] = {K: torch.cat([p['hk'][K] for p in P]) for K in P[0]['hk']}
    Z.update(years=[int(y) for y in yr], ys=ys, ns=None, note='free daily means (R-tail upper, training years), sampled states (B17)')
    torch.save(Z, f + '.tmp')
    os.replace(f + '.tmp', f)


# ------------------------------------------------------------------ sampler
class Samp(W16.Samp):
    """b16_w.Samp on a B17 pool; per-row dead ends; X1: W3 / W4 values without gradient."""

    def __init__(self, nets, name, seed, stop34=False):
        super().__init__(nets, name, seed)
        self.stop34 = stop34
        self.Z['hk'] = {K: x for K, x in self.Z['hk'].items()}

    def split(self, G, s, i):
        none = super().split(G, s, i)
        self._dead = self._dead | none
        if self.stop34 and s < 5:
            from b1.core import children
            for k_, i_ in children(s, i):
                G.ts.hk[k_][:, i_, 0] = G.ts.hk[k_][:, i_, 0].detach()
        return none

    def run(self, rows, j):
        self._dead = torch.zeros(len(rows), dtype=torch.bool, device=dev)
        V3, _ = super().run(rows, j)
        return V3, self._dead.clone()

    def real_win(self, j):
        """real 3-h means (rows = the pool's years) of segments j-1, j, j+1, each with the mean before it: list of (Y, 49), first index."""
        return [(self.real3[:, q * 48 - 1:(q + 1) * 48], q * 48 - 1) for q in (j - 1, j, j + 1) if 1 <= q <= 60]


def pairs(V3, k0):
    """V3 (B, n) 3-h means, k0 = global index of V3[:, 0] -> d_L, d_H, J (flat), same-6-h flag, mask of switch pairs."""
    a, b = V3[:, :-1], V3[:, 1:]
    la, lb = (a < CALM).detach(), (b < CALM).detach()
    sw = la != lb
    low, high = torch.where(la, a, b), torch.where(la, b, a)
    k = k0 + torch.arange(V3.shape[1] - 1, device=V3.device)
    same6 = (k % 2 == 0)[None].expand_as(sw)
    return (CALM - low)[sw], (high - CALM)[sw], (high - low)[sw], same6[sw]


def qalign(g, r, kind):
    K = min(len(g), len(r), 64)
    if K < 2:
        return g.sum() * 0.
    q = (torch.arange(K, device=g.device, dtype=torch.float32) + .5) / K
    e = torch.quantile(g, q) - torch.quantile(r.to(g.dtype), q).detach()
    w = 1 + 4 * q ** 2
    return (w * (torch.relu(e) + .3 * torch.relu(-e))).mean() if kind == 'J' else (w * e.abs()).mean()


def l_sw(G, R):
    """G, R: (dL, dH, J, same6) generated / real -> L_sw, parts."""
    parts = {}
    ok = all(int(m.sum()) >= 32 and int((~m).sum()) >= 32 for m in (G[3], R[3]))
    groups = [(G[3], R[3]), (~G[3], ~R[3])] if ok else [(torch.ones_like(G[3]), torch.ones_like(R[3]))]
    L = 0.
    for nm, i in (('J', 2), ('dL', 0), ('dH', 1)):
        x = sum(qalign(G[i][mg], R[i][mr], nm) for mg, mr in groups)
        parts[nm] = x
        L = L + x
    return L, parts


def stds(V3, j):
    """std of the 3-h means of each 12-h block and of each day of the segment (V3 without the mean before it: (B, 48))."""
    return V3.reshape(len(V3), -1, 4).std(-1).reshape(-1), V3.reshape(len(V3), -1, 8).std(-1).reshape(-1)


def l_keep(V3g, Rw):
    a, b = stds(V3g[:, 1:], 0)
    ra = torch.cat([stds(x[:, 1:], 0)[0] for x, _ in Rw])
    rb = torch.cat([stds(x[:, 1:], 0)[1] for x, _ in Rw])
    return qmatch(a, ra.to(a.dtype)) + qmatch(b, rb.to(b.dtype))


def real_pairs(Rw):
    P = [pairs(x, k0) for x, k0 in Rw]
    return [torch.cat([p[i] for p in P]) for i in range(4)]


def losses(S, rows, j, x1=False):
    V3, dead = S.run(rows, j)
    keep = ~dead
    Rw = S.real_win(j)
    k0 = j * 48 - 1
    Gp = pairs(V3[keep], k0)
    if x1:
        return dict(J2=(Gp[2] ** 2).mean() if len(Gp[2]) else V3.sum() * 0., dead=float(dead.float().mean()), n=len(Gp[2]))
    Ls, parts = l_sw(Gp, real_pairs(Rw))
    return dict(sw=Ls, keep=l_keep(V3[keep], Rw), dead=float(dead.float().mean()), n=len(Gp[2]), **parts)


def main(col):
    rho, inp = SPEC[col]
    x1 = col == 'X1'
    if os.path.exists(f'{MD}/{col}.json'):
        return
    os.makedirs(MD, exist_ok=True)
    t0 = time.time()
    torch.manual_seed(0)
    nets = W16.start()
    for n in nets.values():
        n.nb.weight.requires_grad_(False)
    train = ['W5'] if x1 else list(WS3)
    for t in WS3:
        if t not in train:
            for p in nets[t].parameters():
                p.requires_grad_(False)
    ps = [p for t in train for p in nets[t].parameters() if p.requires_grad]
    Tr, Ho = T.LowData(['Kasso'], [0], 'tr'), T.LowData(['Kasso'], [0], 'ho')
    P = Samp(nets, 'trR', 11, x1)
    Pf = Samp(nets, 'trF', 13) if inp == 'mix' else None
    Ph = Samp(nets, 'hoR', 12, x1)
    HS = [7, 33] if SM else [3, 10, 17, 24, 31, 38, 45, 52]

    def ev():
        for n in nets.values():
            n.eval()
        m = [T.low_full(nets[t], Ho, t) for t in WS3]
        for n in nets.values():
            n.eval()
        Ph.gen.manual_seed(99)
        o = dict(ce=float(np.mean(m)), types=m)
        with torch.no_grad():
            acc = {}
            for j in HS:
                for k, v in losses(Ph, torch.arange(len(Ph.yr)), j, x1).items():
                    acc.setdefault(k, []).append(float(v))
        o.update({k: float(np.mean(v)) for k, v in acc.items()})
        return o
    opt = torch.optim.AdamW(ps, lr=LR, weight_decay=.01)
    gen = torch.Generator(device=dev).manual_seed(1)
    lam, lk = Lam(1. if x1 else rho), Lam(1.)
    log = [dict(step=0, **ev())]
    print(col, log[0], f'{time.time() - t0:.0f}s', flush=True)
    pack = lambda: dict({t: {k: v.detach().cpu().clone() for k, v in nets[t].state_dict().items()} for t in WS3}, nsite=nets['W3'].e_site.weight.shape[0],
                        site0=int(nets['W3'].site0))
    keep = {0: pack()}
    ndead, nwin = 0., 0
    for it in range(1, STEPS + 1):
        for t in train:
            nets[t].train()
        lm = 0.
        for t in train:
            a, b, _ = T.low_ce(nets[t], Tr, t, NCE, gen, True)
            lm = lm + (a + b) / len(train)
        gm, nm = gnorm(lm, ps)
        for n in nets.values():
            n.eval()
        j = int(torch.randint(1, 59, (1,), generator=P.cpu))
        if Pf is None:
            rows = torch.randint(0, len(P.yr), (BG,), generator=P.cpu)
            L = losses(P, rows, j, x1)
        else:
            ra, rb = torch.randint(0, len(P.yr), (BG // 2,), generator=P.cpu), torch.randint(0, len(Pf.yr), (BG // 2,), generator=P.cpu)
            Va, da = P.run(ra, j)
            Vb, db = Pf.run(rb, j)
            V3, dead = torch.cat([Va, Vb]), torch.cat([da, db])
            Rw = P.real_win(j)
            Gp = pairs(V3[~dead], j * 48 - 1)
            Ls, parts = l_sw(Gp, real_pairs(Rw))
            L = dict(sw=Ls, keep=l_keep(V3[~dead], Rw), dead=float(dead.float().mean()), n=len(Gp[2]), **parts)
        ndead, nwin = ndead + L['dead'], nwin + 1
        if x1:
            ga, na = gnorm(L['J2'], ps)
            lv = lam(nm, na)
            grads = [x + lv * y for x, y in zip(gm, ga)]
            msg = f"J2 {float(L['J2']):.3f} lam {lv:.3g}"
        else:
            ga, na = gnorm(L['sw'], ps, True)
            gk, nk = gnorm(L['keep'], ps)
            lv, kv = lam(nm, na), lk(nm, nk)
            grads = [x + lv * y + kv * z for x, y, z in zip(gm, ga, gk)]
            msg = f"sw {float(L['sw']):.3f} (J {float(L['J']):.3f} dL {float(L['dL']):.3f} dH {float(L['dH']):.3f}) keep {float(L['keep']):.3f} lam {lv:.3g} {kv:.3g}"
        for p, g in zip(ps, grads):
            p.grad = g
        torch.nn.utils.clip_grad_norm_(ps, 1.)
        opt.step()
        if it % 50 == 0 or it < 4:
            print(col, it, f'{time.time() - t0:.0f}s CE {float(lm):.4f}', msg, f"dead windows {L['dead']:.3f} pairs {L['n']}",
                  f'{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB', flush=True)
        if it % EVERY == 0:
            log.append(dict(step=it, sec=time.time() - t0, lam=lam.value(), lam_keep=None if x1 else lk.value(), dead_share=ndead / nwin, **ev()))
            print(col, log[-1], flush=True)
            keep[it] = pack()
            json.dump(log, open(f'{MD}/{col}_log.json', 'w'), indent=1)
            if it in (500, STEPS):
                torch.save(keep[it], f'{MD}/{col}@{500 if it == 500 else 2000}.pt')
            if SM and it == STEPS:
                torch.save(keep[it], f'{MD}/{col}@500.pt')
    La, Lk = lam.value(), (None if x1 else lk.value())
    score = (lambda r: r['ce'] + La * r['J2']) if x1 else (lambda r: r['ce'] + La * r['sw'] + Lk * r['keep'])
    for r in log:
        r['score'] = score(r)
    best = min(log, key=lambda r: r['score'])
    torch.save(keep[best['step']], f'{MD}/{col}.pt')
    json.dump(dict(col=col, rho=rho, lam=La, lam_keep=Lk, best=best, start=log[0], dce=best['ce'] / log[0]['ce'] - 1, dead_share=ndead / max(nwin, 1),
                   log=log, sec=time.time() - t0), open(f'{MD}/{col}.json', 'w'), indent=1)
    print(col, 'best', best, 'CE change', best['ce'] / log[0]['ce'] - 1, flush=True)


def extra(col, grps):
    """best step = 0: the step-2000 checkpoint is evaluated as well (regular + O-1d)."""
    J = json.load(open(f'{MD}/{col}.json'))
    if J['best']['step'] != 0:
        print(col, 'best step', J['best']['step'], '-> nothing extra', flush=True)
        return
    import b1.b16_gen as G16
    import b1.b16_o1 as O1
    O1.df([f'{col}@2000'])
    G16.main(f'{col}@2000', grps.split(','))


if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'pool':
        pool()
    elif a == 'free':
        free()
    elif a == 'extra':
        extra(sys.argv[2], sys.argv[3])
    else:
        main(a)
