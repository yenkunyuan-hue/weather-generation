"""B6 generation: Gen4 (B4 lookahead, jump bounds) with the B6 lower nets (z tokens decoded through M: f = sigmoid(mu + sigma z)),
per-level histogram fallback, K = 256 TopNet candidates per 6-d segment when anything weights the top level, and the
boundary weights G_top / G_low (list of WModels per level; their clipped log weights add = weights multiply).

python -m b1.b6_gen G0 | G1cls | G1tilt | G2 : 200 unconstrained synthetic years (given quantities from the train calendar
years, cycled; rows 180-199 = holdout), saved as b6_{tag}.npz (+ b6_G0_state.pt for the section 6b fine-tune), then
the calm lookahead q is fit on them (B4 MLP version, b6_q_{tag}.pt)."""
import json
import math
import os
import pickle
import sys
import time

import numpy as np
import torch

from b1.b3core import LI, NB, TI_TOP, TopNet, build_top, top_days
from b1.b4_gen import BLK6, LookMLP, Gen4, TOPSET
from b1.b4core import BSEG, NINF, block_range, lgather, SMAX3
from b1.b6core import AR6, GROUPS, WT, build6, group_of, load_m, load_w, m_t, phi_low, phi_top, site_stats
from b1.core import KINDS, SPL, children, n_of
from b1.prep import OUT

dev = os.environ.get('B1_DEV', 'cuda')
NY = int(os.environ.get('B6_NY', 200))
NTR = int(os.environ.get('B6_NTR', 180))
PFX = os.environ.get('B6_PFX', 'b6')
WTAG = os.environ.get('B6_WTAG', 'r1')
FTP = os.environ.get('B6_FTPFX', 'b6_ft')


def window(R, eps):
    """R (B, L) log pmf -> (B, L + 2 eps), entry k = log sum R[k - 2 eps .. k] (centre k - eps); eps = 0: R."""
    if eps == 0:
        return R
    Rp = torch.nn.functional.pad(R, (2 * eps, 2 * eps), value=NINF)
    return torch.logsumexp(Rp.unfold(1, 2 * eps + 1, 1), -1)


class Gen6(Gen4):
    def __init__(self, top, nets, sel, hist, bins, a6, st, seqs, nsamp, dev, seed, sc, T, qn, M, sst, wl=(), jump=None,
                 wtop=(), wlow=None, ncand=256):
        super().__init__(top, nets['K'], bins, a6, st, seqs, nsamp, dev, seed, sc, T, qn, look=None, wl=wl, jump=jump)
        self.nets, self.M, self.sst, self.ncand = nets, M, sst, ncand
        self.hmode = {t: sel[t]['use'] == 'hist' for t in WT}
        self.hist = {t: tuple(torch.tensor(a, dtype=torch.float64, device=dev) for a in hist[t]) for t in WT}
        self.wtop = [w for w in wtop if w.on]
        self.wlow = {s: [w for w in (wlow or {}).get(s, []) if w.on] for s in (3, 4, 5)}
        self.ztok = {s: torch.full((self.B, n_of(SPL[s][1], self.H)), -1, dtype=torch.long, device=dev) for s in (3, 4, 5)}
        self.zfine = {s: torch.full_like(self.ztok[s], -1) for s in (3, 4, 5)}
        self.wlog = {'top': [], 3: [], 4: [], 5: []}
        self.tau, self.eps = 0., 0                  # B6 supplement P1 (pruning) / P2 (tolerance); defaults = C4 behaviour
        self.cum5 = torch.zeros(self.B, device=dev)
        self.Teff = None

    def prune(self, L):
        if self.tau <= 0 or L is None:
            return L
        m = L.max(1, keepdim=True).values
        return torch.where(L < m + math.log(self.tau), torch.full_like(L, NINF), L)

    # ------------------------------------------------------------ nets
    def head(self, typ, toks, rows):
        x, role, m, cond = toks
        tid = torch.full((len(rows),), (TI_TOP if typ in TOPSET else LI)[typ], device=self.dev)
        net = self.top if typ in TOPSET else self.nets[group_of(typ)]
        hq = net.trunk(x, role, m, cond, tid)
        return net, hq, net.head_c(hq)

    @torch.no_grad()
    def sample(self, net, toks, typ, tid, ncls=None):
        net, hq, lc = self.head(typ, toks, self.bb)
        if ncls is not None:
            lc = lc.masked_fill(torch.arange(NB, device=self.dev)[None] >= ncls[:, None], -1e9)
        c = torch.multinomial(torch.softmax(lc, -1), 1, generator=self.gen).squeeze(1)
        f = torch.multinomial(torch.softmax(net.fine(hq, c), -1), 1, generator=self.gen).squeeze(1)
        v = self.mid[typ][c, f] if typ in self.mid else None
        return c, v

    def low_draw(self, typ, i, ncls=None):
        ii = torch.full((self.B,), i, device=self.dev)
        return self.sample(None, build6(self.ts, typ, self.bb, ii, self.M, self.sst, None, self.a6s), typ, LI[typ], ncls)

    def block_quantile(self, blk):
        if self.qn is not None:
            super().block_quantile(blk)

    # ------------------------------------------------------------ top level
    def top_cands6(self, j):
        ts, B, K = self.ts, self.B, self.ncand
        rows = self.bb.repeat_interleave(K)
        N = len(rows)
        jj = torch.full((N,), j, device=self.dev)
        tau = torch.zeros(N, 4, device=self.dev)
        sig = torch.zeros(N, device=self.dev)
        days = torch.zeros(N, 6, device=self.dev)
        todo = torch.ones(N, dtype=torch.bool, device=self.dev)
        for tries in range(20):
            for k in range(5):
                typ = f'T{k + 1}' if k < 4 else 'S5'
                x, role, m, cond = build_top(ts, typ, rows, jj)
                x[:, 0, 0:4] = tau * (torch.arange(4, device=self.dev) < k).float()
                net, hq, lc = self.head(typ, (x, role, m, cond), rows)
                if typ == 'S5':
                    lc = lc.masked_fill(torch.arange(NB, device=self.dev)[None] >= 2, -1e9)
                c = torch.multinomial(torch.softmax(lc, -1), 1, generator=self.gen).squeeze(1)
                if typ == 'S5':
                    sig = torch.where(todo, 2. * c - 1, sig)
                else:
                    f = torch.multinomial(torch.softmax(net.fine(hq, c), -1), 1, generator=self.gen).squeeze(1)
                    tau[:, k] = torch.where(todo, self.mid[typ][c, f], tau[:, k])
            dc = top_days(ts.m6raw[rows, j], ts.SS[rows, j], tau, sig, ts.g[rows, j])
            neg = (dc < 0).any(1)
            ok = todo & ~neg
            days = torch.where(ok[:, None], dc, days)
            self.stats['neg_rows'] += int((todo & neg).sum())
            todo = todo & neg
            if not todo.any():
                break
        if todo.any():
            self.stats['neg_fail'] += int(todo.sum())
            days = torch.where(todo[:, None], ts.m6raw[rows, j][:, None].expand(-1, 6), days)
        return tau.view(B, K, 4), sig.view(B, K), days.view(B, K, 6)

    def top_logw(self, j, days):
        """G_top log weight of the candidates (B, C) (0 for the first segment)."""
        if not self.wtop or j == 0:
            return None
        ts, sd = self.ts, self.sst['sig_d']
        m6, s6 = ts.m6raw.double(), ts.s6raw.double().clamp_min(.1)
        dl = ts.hk[24][:, 6 * j - 1, 0].double()
        d = days.double()
        C = d.shape[1]
        e = lambda z: z[:, None].expand(-1, C)
        up = e((dl - m6[:, j - 1]) / s6[:, j - 1])
        u1 = (d[..., 0] - m6[:, j, None]) / s6[:, j, None]
        u6 = (d[..., 5] - m6[:, j, None]) / s6[:, j, None]
        de = (d[..., 0] - dl[:, None]) / sd
        gp = e((m6[:, j] - m6[:, j - 1]) / sd)
        gn = e((m6[:, j + 1] - m6[:, j]) / sd) if j + 1 < self.n6 else torch.zeros_like(u1)
        Bq = torch.stack([up, u1, u6, de, gp, gn], -1)
        lw = sum(w.logw_t(phi_top(Bq, w.thr)) for w in self.wtop)
        self.wlog['top'].append(lw.float().cpu())
        return lw

    def top_unit4(self, j):
        ts = self.ts
        self.cur = (j, None)
        if not ('top' in self.wl or self.jump or self.wtop):
            return self.top_unit(j)
        self.stats['units'] += 1
        tau, sig, days = self.top_cands6(j)
        C = self.ncand
        left0 = ts.hk[24][:, 6 * j - 1, 0] if j > 0 else None
        rightN = ts.m6raw[:, j + 1] if j + 1 < self.n6 else None
        logw = exc = None
        if 'top' in self.wl:
            logw = self.prune(self.look.cand(j, 24, 6 * j, days.double(), left0, rightN))
        lw = self.top_logw(j, days)
        if lw is not None:
            logw = lw if logw is None else logw + lw
        if self.jump:
            dd = days if left0 is None else torch.cat([left0[:, None, None].expand(-1, C, 1), days], -1)
            exc = (dd.diff(dim=-1).abs().max(-1).values - self.jump[24]).double()
        lp = torch.full((self.B, C), -math.log(C), dtype=torch.float64, device=self.dev)
        k = self.choose('top', lp, logw, exc)
        sel = lambda X: X[self.bb, k]
        ts.tau[:, j], ts.sig[:, j] = sel(tau), sel(sig)
        ts.hk[24][:, 6 * j:6 * j + 6, 0] = sel(days)
        self.derive_upper(j)
        if 'top' in self.wl:
            self.look.push(24, 6 * j, sel(days)[:, None].double(), left0, rightN)

    # ------------------------------------------------------------ wind splits
    def low_logw(self, s, a, b, left, rightP, ka):
        if not self.wlow[s] or left is None or rightP is None:
            return None
        sc = self.sst['sig_l'][str(ka)]
        ex = lambda z: z.view(-1, *([1] * (a.dim() - 1))).double()
        Bq = torch.stack([(a.double() - ex(left)) / sc, (b.double() - a.double()) / sc, (ex(rightP) - b.double()) / sc], -1)
        lw = sum(w.logw_t(phi_low(Bq, w.thr)) for w in self.wlow[s])
        if len(self.wlog[s]) < 400:
            self.wlog[s].append(lw.float().cpu())
        return lw

    def w_split4(self, s, i):
        ts = self.ts
        typ = f'W{s}'
        kp = SPL[s][1]
        (ka, ia), (kb, ib) = children(s, i)
        ii = torch.full((self.B,), i, device=self.dev)
        mu, ls, p, _, _ = m_t(self.M, ts, kp, self.bb, ii, self.sst)
        mu, sg = mu.double(), ls.double().exp()
        hist = self.hmode[typ]
        if hist:
            lpc = self.hist[typ][0][None].expand(self.B, -1)
            lf_all = lambda: self.hist[typ][1][None].expand(self.B, -1, -1)
            lf_c = lambda c: self.hist[typ][1][c]
        else:
            toks = build6(ts, typ, self.bb, ii, self.M, self.sst, None, self.a6s)
            net, hq, lc = self.head(typ, toks, self.bb)
            lpc = torch.log_softmax(lc, -1).double()
            lf_all = lambda: torch.log_softmax(net.head_f(hq[:, None] + net.e_c.weight[None]), -1).double()
            lf_c = lambda c: torch.log_softmax(net.fine(hq, c), -1).double()
        pd = p.double()

        def kids(z):
            e = (lambda u: u[:, None]) if z.dim() > 1 else (lambda u: u)
            f = torch.sigmoid(e(mu) + e(sg) * z.double())
            f = torch.where(e(pd) > 0, f, torch.full_like(f, .5))
            return 2 * e(pd) * f, 2 * e(pd) * (1 - f), f

        weighted = typ in self.wl
        jump = self.jump is not None
        lw_on = bool(self.wlow[s])
        left = ts.hk[ka][:, ia - 1, 0] if ia > 0 else None
        rightP = ts.hk[kp][:, i + 1, 0] if i + 1 < n_of(kp, self.H) else None
        D = self.jump[ka] if jump else None

        def excess(a, b):
            e = (a - b).abs()
            if left is not None:
                e = torch.maximum(e, (a - left.double().view(-1, *([1] * (a.dim() - 1)))).abs())
            return (e - D).double()

        if s == 5 and (weighted or jump or lw_on):
            lpj = (lpc[:, :, None] + lf_all()).reshape(self.B, -1)
            a, b, _ = kids(self.mid[typ].reshape(-1)[None].expand(self.B, -1))
            logw = dev_ = None
            if weighted:
                sa = self.sc.s_t(a.float(), self.ctx3[:, ia:ia + 1]) * self.cal3[:, ia:ia + 1]
                sb = self.sc.s_t(b.float(), self.ctx3[:, ib:ib + 1]) * self.cal3[:, ib:ib + 1]
                blk = int(BLK6[i * 6 // 144])
                Tb = self.T[:, blk] if self.Teff is None else self.Teff
                need = Tb[:, None].long() - self.lex.long()[:, None] - sa - sb
                R = self.look.right(i)
                e = self.eps
                logw = self.prune(lgather(window(R, e), need + e))
                lo = torch.isfinite(R).float().argmax(1)
                hi = R.shape[1] - 1 - torch.isfinite(R).flip(1).float().argmax(1)
                dev_ = torch.maximum(lo[:, None] - (need + e), (need - e) - hi[:, None]).clamp_min(0).double()
            lw = self.low_logw(s, a, b, left, rightP, ka)
            if lw is not None:
                logw = lw if logw is None else logw + lw
            k = self.choose('W5', lpj, logw, excess(a, b) if jump else None, dev_)
            c, f = torch.div(k, NB, rounding_mode='floor'), k % NB
        elif weighted or jump or lw_on:
            zmed = self.mid[typ][:, NB // 2][None].expand(self.B, -1)
            a, b, _ = kids(zmed)
            logw = None
            if weighted:
                logw = self.prune(self.look.cand(i, ka, ia, torch.stack([a, b], -1), left.double() if left is not None else None,
                                                 rightP.double() if rightP is not None else None))
            lw = self.low_logw(s, a, b, left, rightP, ka)
            if lw is not None:
                logw = lw if logw is None else logw + lw
            c = self.choose(typ, lpc, logw, excess(a, b) if jump else None)
            lf = lf_c(c)
            if jump:
                af, bf, _ = kids(self.mid[typ][c])
                f = self.choose(typ + 'f', lf, None, excess(af, bf))
            else:
                f = torch.multinomial(lf.exp(), 1, generator=self.gen).squeeze(1)
        else:
            c = torch.multinomial(lpc.exp(), 1, generator=self.gen).squeeze(1)
            f = torch.multinomial(lf_c(c).exp(), 1, generator=self.gen).squeeze(1)
        z = self.mid[typ][c, f]
        a, b, f_ = kids(z)
        a, b, f_ = a.float(), b.float(), f_.float()
        self.ztok[s][:, i], self.zfine[s][:, i] = c, f
        ts.hk[ka][:, ia, 0] = a
        ts.hk[kb][:, ib, 0] = b
        ts.hk[ka][:, ia, 3] = ts.hk[kb][:, ib, 3] = (f_ - .5).abs()
        if s == 5:
            inc = (self.sc.s_t(a, self.ctx3[:, ia]) * self.cal3[:, ia] + self.sc.s_t(b, self.ctx3[:, ib]) * self.cal3[:, ib]).float()
            self.lex += inc
            self.cum5 += inc
        if weighted and s < 5:
            self.look.push(ka, ia, torch.stack([a, b], -1)[:, None].double(), left.double() if left is not None else None,
                           rightP.double() if rightP is not None else None)

    def report(self):
        Tq, self.Tq = self.Tq, (self.Tq or [np.zeros(self.B)])
        R = super().report()
        self.Tq = Tq
        R['wlog'] = {str(k): (torch.cat([x.reshape(-1) for x in v]).numpy() if v else np.zeros(0)) for k, v in self.wlog.items()}
        return R


# ---------------------------------------------------------------- loading
def load_low(tag=''):
    nets, steps = {}, {}
    for g in GROUPS:
        n = AR6().to(dev).eval()
        f = f'{OUT}/{FTP}_{g}.pt' if (tag == 'ft' and os.path.exists(f'{OUT}/{FTP}_{g}.pt')) else f'{OUT}/{PFX}_low_{g}_best.pt'
        ck = torch.load(f, map_location=dev)
        n.load_state_dict(ck['net'])
        nets[g], steps[g] = n, ck['step']
    return nets, steps


def load_top(tag=''):
    top = TopNet().to(dev).eval()
    f = f'{OUT}/{FTP}_TOP.pt' if (tag == 'ft' and os.path.exists(f'{OUT}/{FTP}_TOP.pt')) else f'{OUT}/B3_top_best.pt'
    ck = torch.load(f, map_location=dev)
    top.load_state_dict(ck['net'])
    return top


def load_sel_hist(tag=''):
    sel = json.load(open(f'{OUT}/{PFX}_sel.json'))
    hist = pickle.load(open(f'{OUT}/{PFX}_hist.pkl', 'rb'))
    if tag == 'ft' and os.path.exists(f'{OUT}/{FTP}_hist.pkl'):
        hist = pickle.load(open(f'{OUT}/{FTP}_hist.pkl', 'rb'))
    return sel, hist


def weights_of(kind, rounds=('r1',)):
    """kind 'cls' | 'tilt' | None -> (wtop list, wlow dict)."""
    if kind is None:
        return (), None
    wt, wl = [], {3: [], 4: [], 5: []}
    for r in rounds:
        W = load_w(WTAG if r == 'r1' else r)[kind]
        wt.append(W['top'])
        for s in (3, 4, 5):
            wl[s].append(W[s])
    return wt, wl


# ---------------------------------------------------------------- unconstrained synthetic years
@torch.no_grad()
def synth(D, top, nets, sel, hist, M, sst, wkind=None, rounds=('r1',), ny=NY, seed=2024, bs=50, keep_state=False):
    yrs = D['yr_tr']
    idx = [k % len(yrs) for k in range(ny)]
    wt, wl = weights_of(wkind, rounds)
    T0 = torch.zeros(1, 12)
    out = {f'V{K}': [] for K in (144, 24, 12, 6, 3)}
    out.update({f'Z{s}': [] for s in (3, 4, 5)}, **{f'ZF{s}': [] for s in (3, 4, 5)})
    state, ess, wlog = [], [], {}
    for a in range(0, ny, bs):
        seqs = [yrs[k] for k in idx[a:a + bs]]
        G = Gen6(top, nets, sel, hist, D['bins6'], D['a6'], D['st'], seqs, 1, dev, seed + a, D['sc'],
                 T0.expand(len(seqs), -1), None, M, sst, wtop=wt, wlow=wl)
        G.skeleton()
        for K in (144, 24, 12, 6, 3):
            out[f'V{K}'].append(G.ts.hk[K][..., 0].cpu().numpy())
        for s in (3, 4, 5):
            out[f'Z{s}'].append(G.ztok[s].cpu().numpy()), out[f'ZF{s}'].append(G.zfine[s].cpu().numpy())
        ess += G.ess
        for k, v in G.wlog.items():
            wlog.setdefault(str(k), []).extend(x.reshape(-1).numpy() for x in v)
        if keep_state:
            state.append(dict(hk={K: G.ts.hk[K].cpu() for K in KINDS}, tau=G.ts.tau.cpu(), sig=G.ts.sig.cpu()))
        print('synth', a + len(seqs), '/', ny, G.stats, flush=True)
    res = {k: np.concatenate(v) for k, v in out.items()}
    res['year_idx'] = np.array(idx)
    info = dict(ess=np.array(ess), wlog={k: (np.concatenate(v) if v else np.zeros(0)) for k, v in wlog.items()})
    return res, state, info


def ess_summary(info):
    e = info['ess']
    r = {}
    if len(e):
        r['ess'] = dict(p5=float(np.percentile(e, 5)), p25=float(np.percentile(e, 25)), p50=float(np.median(e)),
                        p75=float(np.percentile(e, 75)), mean=float(e.mean()), frac_lt2=float((e < 2).mean()))
    for k, v in info['wlog'].items():
        if len(v):
            w = np.exp(v)
            r[f'w_{k}'] = dict(p1=float(np.percentile(w, 1)), p50=float(np.median(w)), p99=float(np.percentile(w, 99)),
                               at_lo=float((v <= -math.log(20) + 1e-6).mean()), at_hi=float((v >= math.log(20) - 1e-6).mean()))
    return r


# ---------------------------------------------------------------- calm lookahead q on a synthetic set
def fit_q(D, Z, tag):
    import b1.b4_q as Q4
    from b1.b4core import QK, level_np
    thr = D['sc_formal']
    yrs = D['yr_tr']
    rows = []
    for n, yi in enumerate(Z['year_idx']):
        V = {K: Z[f'V{K}'][n] for K in (144, 24, 12, 6, 3)}
        rows.append({K: level_np(V, yrs[yi], K, thr) for K in QK})
    Q4.dev, Q4.NTR = dev, NTR
    res, nets = {}, {}
    for K in QK:
        best = None
        for kind in (['cat', 'bb'] if K == 144 else ['cat']):
            net, r = Q4.train_q(K, kind, rows)
            res[f'{K}_{kind}'] = r
            if best is None or r['hold_nll'] < best[1]['hold_nll']:
                best = (net, r, kind)
        nets[K] = best[0]
        res[f'{K}_chosen'] = best[2]
    for K in QK:
        c = Q4.calib(rows[NTR:], nets, K)
        res[f'calib_{K}'] = c
        sig = 0.
        if c['cov90'] < .75:
            grid = (2, 4, 6, 8, 12, 16, 24, 32, 44, 60, 80, 108, 140)
            fits = {s: Q4.calib(rows[:NTR:6], nets, K, s)['nll'] for s in grid}
            sig = float(min(fits, key=fits.get))
            res[f'sigma_fit_{K}'] = fits
            res[f'calib_{K}_widened'] = Q4.calib(rows[NTR:], nets, K, sig)
        nets[K].sigma = sig
        res[f'sigma_{K}'] = sig
        print('q', tag, K, res[f'{K}_chosen'], res[f'{K}_{res[f"{K}_chosen"]}'], c, 'sigma', sig, flush=True)
    torch.save({K: dict(sd=nets[K].state_dict(), kind=nets[K].kind, sigma=nets[K].sigma) for K in QK}, f'{OUT}/b6_q_{tag}.pt')
    json.dump(res, open(f'{OUT}/b6_q_{tag}.json', 'w'), indent=1)
    return res


def load_q6(tag, dev_=None):
    from b1.b4core import QNet
    dv = dev_ or dev
    ck = torch.load(f'{OUT}/b6_q_{tag}.pt', map_location=dv)
    out = {}
    for K, c in ck.items():
        n = QNet(K, c['kind']).to(dv).eval()
        n.load_state_dict(c['sd'])
        n.sigma = c['sigma']
        out[K] = n
    return out


def load_all():
    from b1.b4_prep import load
    from b1.b4_tree import thr_formal
    from b1.b6core import prep6
    st = site_stats()
    D = prep6(load(), load_m('cpu'), st)
    D['sc_formal'] = thr_formal()
    D['sc'] = D['sc_formal']
    return D, st


def main():
    tag = sys.argv[1]
    t0 = time.time()
    D, sst = load_all()
    M = load_m(dev)
    ft = 'ft' if tag == 'G2' else ''
    top, (nets, steps) = load_top(ft), load_low(ft)
    sel, hist = load_sel_hist(ft)
    wkind = {'G0': None, 'G1cls': 'cls', 'G1tilt': 'tilt', 'G2': None}[tag]
    Z, state, info = synth(D, top, nets, sel, hist, M, sst, wkind, keep_state=(tag == 'G0'))
    np.savez(f'{OUT}/b6_{tag}.npz', **Z)
    if state:
        torch.save(state, f'{OUT}/b6_G0_state.pt')
    summ = ess_summary(info)
    summ['sec_gen'] = time.time() - t0
    print(tag, 'generated', f'{time.time() - t0:.0f}s', json.dumps(summ), flush=True)
    res = fit_q(D, Z, tag)
    json.dump(dict(gen=summ, q=res, sec=time.time() - t0), open(f'{OUT}/b6_gen_{tag}.json', 'w'), indent=1)
    print('done', f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
