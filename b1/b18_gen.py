"""B18 section 2: R-tail (S1) with an extra re-run rule on the intra-day std (wind only). Sampling only, every weight is S1's.

  R-m1 / R-m05   month block: R-tail's calm condition as is, plus |block intra-day std error| <= b and
                 |cumulative intra-day variance error from Jan 1| <= ((1 + c)^2 - 1) * the year's real total (same absolute tolerance at
                 every block, as R-tail's calm rule); c = 1 % / 0.5 %. Both checks also on the redrawn tail of block b - 1.
                 50 attempts per block, then the attempt with the smallest max(ratio to its tolerance) stays (row marked not passed).
  R-y            plain R-tail year; kept only if |year intra-day std error| <= 1 %, else the whole year again, at most 50 years.
  S1             plain R-tail (control with solar).
Intra-day std of a stretch = sqrt(mean over its days of the variance of the 24 hourly values around the day's mean).

python -m b1.b18_gen run COL GROUP[,GROUP..]    GROUP hold | eval | train (x 8, one batch = S1's random start) | p3 (2010, 2021, 2023 x 8)
python -m b1.b18_gen x2024 COL N [ROUND]        2024 x N rows, seed as S1's y2024 set (+ ROUND)  -> gen/X_{COL}_2024_r{ROUND}.npz
"""
import json
import os
import sys
import time

import numpy as np
import torch

import b1.b15r_gen as R
from b1.b15s_gen import BSEG, CALM, GEN, H, KMAX, NBLK, SLOTS, dev, groups
from b1.prep import OUT

BD = f'{OUT}/b18' + ('/smk' if os.environ.get('B18_SMOKE') else '')
GD = f'{BD}/gen'
S1J = f'{OUT}/b18/s1.json'
TRYMAX = 50
YMAX = int(os.environ.get('B18_YMAX', 50))


def rule(col):
    return dict(S1=None, **{'R-m1': ('m', .01), 'R-m05': ('m', .005), 'R-y': ('y', .01)})[col]


def vday(v, nd):
    """(B, H) hourly -> (B, 366) day variances (0 past the year's end), float64."""
    V = v.double().view(v.shape[0], 366, 24).var(-1, unbiased=False)
    return V * (torch.arange(366, device=v.device)[None] < nd[:, None])


def bsum(V):
    return torch.stack([V[:, 6 * int(BSEG[b]):6 * int(BSEG[b + 1])].sum(1) for b in range(NBLK)], 1)


class R18(R.Re):
    def __init__(self, col, seed, years, nsamp, gseed):
        self.r18 = rule(col)
        super().__init__('R-tail', seed, years, nsamp, gseed)
        Y = GEN.all_years()
        ys = list(dict.fromkeys(years))
        Vr = torch.zeros(len(ys), 366, dtype=torch.float64, device=dev)
        for i, y in enumerate(ys):
            q = Y[y]
            nd = q['ndays']
            v = torch.tensor(np.asarray(q['v'][:nd * 24], float), device=dev)
            Vr[i, :nd] = v.view(nd, 24).var(-1, unbiased=False)
        self.Vsrc = bsum(Vr)                     # (NYs, 12) real day variances summed per block
        self.Vs = self.Vsrc[self.yi]
        self.bb = float(json.load(open(S1J))['b']) if self.r18 else None
        self.Vgen = torch.zeros(self.N, NBLK, dtype=torch.float64, device=dev)

    def rows(self, i):
        super().rows(i)
        self.Vs = self.Vsrc[self.yi]
        self.Vgen = torch.zeros(self.N, NBLK, dtype=torch.float64, device=dev)

    def year_pass(self):
        if not self.r18 or self.r18[0] != 'm':
            super().year_pass()
            nd = self.ndy[self.yi]
            self.Vgen = bsum(vday(self.A['v'], nd))
            return
        Cs, N, Vs = self.Cs, self.N, self.Vs
        c = self.r18[1]
        tcI_f = (1 + c) ** 2 - 1
        bb = self.bb
        L = self.log = dict(tries=np.zeros((N, NBLK), int), ok=np.zeros((N, NBLK), bool), first=np.zeros((N, NBLK)), first_ok=np.zeros((N, NBLK), bool),
                            first_ok_calm=np.zeros((N, NBLK), bool), first_ok_intra=np.zeros((N, NBLK), bool),
                            fail_block=np.zeros((N, NBLK), int), fail_cum=np.zeros((N, NBLK), int), fail_both=np.zeros((N, NBLK), int),
                            fail_calm_only=np.zeros((N, NBLK), int), fail_intra_only=np.zeros((N, NBLK), int), fail_calm_intra=np.zeros((N, NBLK), int),
                            dead_all=np.zeros((N, NBLK, 3)), fb=np.zeros((N, NBLK), bool), prev_redrawn=np.zeros((N, NBLK), int), days=np.zeros((N, NBLK), int))
        for b in range(NBLK):
            self.base = {k: v.clone() for k, v in self.A.items()}
            Cg0, Vg0 = self.Cgen.clone(), self.Vgen.clone()
            self.cum0 = (self.Cgen[:, :b] - Cs[:, :b]).sum(1)
            cumV0 = (self.Vgen[:, :b] - Vs[:, :b]).sum(1)
            pend, tried = torch.arange(N, device=dev), 0
            best = torch.full((N,), float('inf'), dtype=torch.float64, device=dev)
            while len(pend):
                mode = 'cont' if b > 0 and tried == 0 else self.o['mode']
                kmax = min(KMAX, TRYMAX - tried)
                k = 1 if mode == 'cont' else max(1, min(kmax, SLOTS // len(pend)))
                p = self.starts(b, mode)
                nday = 6 * int(BSEG[b + 1]) - min(p['DF'], 6 * int(BSEG[b + 1]))
                left, per = [], max(1, SLOTS // k)
                for q in range(0, len(pend), per):
                    rr = pend[q:q + per]
                    r = rr.repeat_interleave(k)
                    A, Cg, Cp, dead, fl = self.attempt(b, r, mode)
                    self.fails += fl
                    tb, tc = self.tol(b, r)
                    eb = (Cg - Cs[r, b]).abs()
                    ec = self.cum0[r] + Cg - Cs[r, b]
                    Vb = bsum(vday(A['v'], self.ndy[self.yi[r]]))
                    Vg, ebI = Vb[:, b], ((Vb[:, b] / Vs[r, b].clamp_min(1e-12)).sqrt() - 1).abs()
                    ecI = cumV0[r] + Vg - Vs[r, b]
                    if Cp is not None:
                        ep = (Cp - Cs[r, b - 1]).abs()
                        eb = torch.maximum(eb, ep)
                        ec = ec + Cp - Cg0[r, b - 1]
                        Vp = Vb[:, b - 1]
                        ebI = torch.maximum(ebI, ((Vp / Vs[r, b - 1].clamp_min(1e-12)).sqrt() - 1).abs())
                        ecI = ecI + Vp - Vg0[r, b - 1]
                    ec, ecI = ec.abs(), ecI.abs()
                    tcI = tcI_f * Vs[r].sum(1)
                    if float(Vs[r, b].min()) <= 0:                         # block past the year's end
                        ebI = torch.zeros_like(ebI)
                    fb_, fc = eb > tb, ec > tc
                    fbI, fcI = ebI > bb, ecI > tcI
                    okc, oki = ~fb_ & ~fc, ~fbI & ~fcI
                    good = (okc & oki).view(-1, k)
                    crit = torch.stack([eb / tb, ec / tc, ebI / bb, ecI / tcI], 0).max(0).values.view(-1, k)
                    anyg = good.any(1)
                    s = torch.where(anyg, good.float().argmax(1), crit.argmin(1))
                    sl = torch.arange(len(rr), device=dev) * k + s
                    val = crit.gather(1, s[:, None]).squeeze(1)
                    upd = anyg | (val < best[rr])
                    best[rr] = torch.where(upd, val, best[rr])
                    if upd.any():
                        for kk, t in self.A.items():
                            t[rr[upd]] = A[kk][sl[upd]]
                        self.Cgen[rr[upd], b] = Cg[sl[upd]]
                        self.Vgen[rr[upd], b] = Vg[sl[upd]]
                        U = rr[upd].cpu().numpy()
                        if b:
                            if Cp is not None:
                                self.Cgen[rr[upd], b - 1] = Cp[sl[upd]]
                                self.Vgen[rr[upd], b - 1] = Vb[sl[upd], b - 1]
                                L['ok'][U, b - 1] = (((Cp - Cs[r, b - 1]).abs() <= tb) & (((Vb[:, b - 1] / Vs[r, b - 1].clamp_min(1e-12)).sqrt() - 1).abs() <= bb))[sl[upd]].cpu().numpy()
                            elif tried:
                                self.Cgen[rr[upd], b - 1] = Cg0[rr[upd], b - 1]
                                self.Vgen[rr[upd], b - 1] = Vg0[rr[upd], b - 1]
                    used = torch.where(anyg, s + 1, torch.full_like(s, k))
                    n = torch.arange(k, device=dev)[None] < used[:, None]
                    Rn, un = rr.cpu().numpy(), used.cpu().numpy()
                    if tried == 0:
                        L['first'][Rn, b], L['first_ok'][Rn, b] = Cg.view(-1, k)[:, 0].cpu().numpy(), good[:, 0].cpu().numpy()
                        L['first_ok_calm'][Rn, b], L['first_ok_intra'][Rn, b] = okc.view(-1, k)[:, 0].cpu().numpy(), oki.view(-1, k)[:, 0].cpu().numpy()
                    L['tries'][Rn, b] += un
                    L['days'][Rn, b] += un * nday
                    if Cp is not None:
                        L['prev_redrawn'][Rn, b] += un
                    L['dead_all'][Rn, b] += (dead.view(-1, k, 3) * n[..., None]).sum(1).cpu().numpy()
                    L['ok'][Rn, b] = anyg.cpu().numpy()
                    for nm, m in (('fail_block', fb_ & ~fc), ('fail_cum', fc & ~fb_), ('fail_both', fb_ & fc),
                                  ('fail_calm_only', ~okc & oki), ('fail_intra_only', okc & ~oki), ('fail_calm_intra', ~okc & ~oki)):
                        L[nm][Rn, b] += (m.view(-1, k) & n).sum(1).cpu().numpy()
                    left.append(rr[~anyg])
                    del A
                tried += k
                pend = torch.cat(left)
                if tried >= TRYMAX:
                    break
            print(f'block {b} {time.time() - self.t0:.0f}s tries mean {L["tries"][:, b].mean():.2f} max {L["tries"][:, b].max()} first_ok {L["first_ok"][:, b].mean():.3f}'
                  f' (calm {L["first_ok_calm"][:, b].mean():.3f} intra {L["first_ok_intra"][:, b].mean():.3f}) not passed {int((~L["ok"][:, b]).sum())}/{N}'
                  f' attempts {self.natt}', {k: round(v) for k, v in self.sec.items()}, flush=True)
        L['dead'] = np.stack([np.stack([self.A[f'd{s}'][:, BSEG[b] * 6 * k:BSEG[b + 1] * 6 * k].sum(1).cpu().numpy() for s, k in ((3, 1), (4, 2), (5, 4))], 1) for b in range(NBLK)], 1)
        self.dead = torch.tensor(L['dead'].sum(1), device=dev)

    def run(self):
        self.t0, self.fails, self.days_drawn, self.pw = time.time(), 0, 0, []
        if not self.r18 or self.r18[0] != 'y':
            self.year_pass()
            return self
        N, self.yi0, self.F0, self.W0 = self.N, self.yi, self.F, self.W
        Vt = self.Vsrc[self.yi0].sum(1)
        out, best, tries = None, torch.full((N,), float('inf'), dtype=torch.float64, device=dev), np.zeros(N, int)
        okY, first = np.zeros(N, bool), None
        pend, t = torch.arange(N, device=dev), 0
        while len(pend) and t < YMAX:
            k = 1 if t == 0 else max(1, min(YMAX - t, 8, 336 // len(pend)))
            i = pend.repeat_interleave(k)
            self.rows(i)
            self.year_pass()
            e = (self.Vgen.sum(1) / Vt[i]).sqrt() - 1
            good = (e.abs() <= self.r18[1]).view(-1, k)
            anyg = good.any(1)
            s = torch.where(anyg, good.float().argmax(1), e.abs().view(-1, k).argmin(1))
            sl = torch.arange(len(pend), device=dev) * k + s
            val = e.abs()[sl]
            upd = anyg | (val < best[pend])
            used = torch.where(anyg, s + 1, torch.full_like(s, k))
            if out is None:
                out = dict(A={a: v.clone() for a, v in self.A.items()}, log={a: v.copy() for a, v in self.log.items()}, C=self.Cgen.clone(), V=self.Vgen.clone())
                first = good[:, 0].cpu().numpy()
            else:
                U, V = pend[upd], sl[upd]
                for a, t_ in out['A'].items():
                    t_[U] = self.A[a][V]
                out['C'][U], out['V'][U] = self.Cgen[V], self.Vgen[V]
                for a, x in out['log'].items():
                    x[U.cpu().numpy()] = self.log[a][V.cpu().numpy()]
            best[pend] = torch.where(upd, val, best[pend])
            tries[pend.cpu().numpy()] += used.cpu().numpy()
            okY[pend[anyg].cpu().numpy()] = True
            t += k
            pend = pend[~anyg]
            print(f'year round: tries so far {t} left {len(pend)} {time.time() - self.t0:.0f}s', flush=True)
        self.rows(torch.arange(N, device=dev))
        self.A, self.Cgen, self.Vgen, self.log = out['A'], out['C'], out['V'], out['log']
        self.log.update(ytries=tries, yok=okY, yfirst_ok=first)
        self.dead = torch.tensor(self.log['dead'].sum(1), device=dev)
        return self


def save(K, path, ys, ns, s, extra):
    N_ = lambda x: x.cpu().numpy()
    A = K.A
    nd = N_(K.ndy[K.yi])
    Z = dict(v=N_(A['v'][s]), ghi=N_(A['ghi'][s]), V24=N_(A['hk24'][s, :, 0]), V3=N_(A['hk3'][s, :, 0]), A6=N_(A['A6'][s]), c3=N_(A['c3'][s]).astype(np.int8),
             mdead_row=N_(K.dead[s]), Cgen=N_(K.Cgen[s]), Csrc=N_(K.Cs[s]), Vgen=N_(K.Vgen[s]), Vsrc=N_(K.Vs[s]),
             years=np.array(ys), nsamp=ns, ndays=nd[s][::ns], **{f'L_{k}': v[s] for k, v in K.log.items()})
    low = (Z['v'] < CALM) & (np.arange(H)[None] < 24 * nd[s][:, None])
    C = np.stack([low[:, BSEG[b] * 144:BSEG[b + 1] * 144].sum(1) for b in range(NBLK)], 1)
    assert np.isfinite(Z['v']).all() and np.array_equal(C, Z['Cgen']), 'calm bookkeeping'
    np.savez(f'{path}.tmp.npz', **Z)
    os.replace(f'{path}.tmp.npz', f'{path}.npz')
    json.dump(dict(solver_fails=K.fails, attempts_batch=K.natt, days_drawn=K.days_drawn, rows_batch=K.N, sec=K.sec, **extra), open(f'{path}.json', 'w'), indent=1)


def run(col, grps):
    os.makedirs(GD, exist_ok=True)
    G = dict(p3=([2010, 2021, 2023], 8))
    path = lambda g: f'{GD}/FULL_{col}_s0_{g}'
    grps = [g for g in grps if not os.path.exists(f'{path(g)}.json')]
    for ns in sorted({(G[g] if g in G else groups(g))[1] for g in grps}):
        t0 = time.time()
        gg = [g for g in grps if (G[g] if g in G else groups(g))[1] == ns]
        ys = [y for g in gg for y in (G[g] if g in G else groups(g))[0]]
        torch.manual_seed(7)
        K = R18(col, 0, ys, ns, 7).run()
        o = 0
        for g in gg:
            yy = (G[g] if g in G else groups(g))[0]
            s = slice(o, o + len(yy) * ns)
            o = s.stop
            save(K, path(g), yy, ns, s, dict(col=col, group=g, years=yy, nsamp=ns, sec_total=time.time() - t0, b=K.bb))
        print(col, gg, 'done', f'{time.time() - t0:.0f}s', flush=True)


def x2024(col, n, rnd=0):
    os.makedirs(GD, exist_ok=True)
    path = f'{GD}/X_{col}_2024_r{rnd}'
    if os.path.exists(f'{path}.json'):
        return
    t0 = time.time()
    gs = 7 + 100000 + 1000 * 2024 + rnd
    torch.manual_seed(gs)
    K = R18(col, 0, [2024], n, gs).run()
    save(K, path, [2024], n, slice(0, n), dict(col=col, group='x2024', round=rnd, gseed=gs, sec_total=time.time() - t0, b=K.bb))
    print(col, 'x2024', n, rnd, 'done', f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'run':
        run(sys.argv[2], sys.argv[3].split(','))
    else:
        x2024(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0)
