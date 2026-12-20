"""B10 generator pieces: state DP with the daily feasibility set F(m_d) (section 4), W_day sampling (3.1 / 3.4),
the TS top level (5b), and the mixin that replaces the lower levels of Gen6 / Gen6e.

F(m_d): with net = 8 (m_d - u):  n_L = 0 needs net >= 0;  n_L = 8 needs 0 < -net <= 8 DM;  0 < n_L < 8 needs -net < DM n_L.
State DP (p_V, no d -> p(c_j = 1 | c_{j-1}, x_j)): backward in log space over (c, lows remaining, lows used today); the day-end
check sits inside the DP, so the draw is exact and never dead-ends. M_b with zero probability -> nearest feasible M (logged).
Lower levels: after the top pass (P3, unchanged) -> M_b (V version, T2) -> states -> W_day day by day (all rows at once) ->
12 h / 6 h / 3 h means and share features -> the P3 k splits (K3, K4, K5) read the new wind -> A6 / DF3 in the caller.
TS: before the top pass, M_b (S version) and a p_S state draw give n_s (lows per 6-d segment); each of the 256 top candidates
gets log P_V(n_s | its 6 daily means, c_prev) by an exact forward DP (with F); after the choice the arrangement is drawn by the
backward DP; an infeasible n_s -> the nearest feasible count of the chosen days, difference carried to the next segment of
the block (logged).
"""
import math
import os
import pickle
import time

import numpy as np
import torch

from b1.b10core import U, site10
from b1.b10_wday import NB, NS, build, load_wday, run_coords
from b1.b4_gen import BLK6
from b1.b4core import BSEG, NBLK, SU
from b1.b9_gen import load_models
from b1.b9_state import B3, block_dp, block_feats, x_of
from b1.core import CALM, SPL, n_of
from b1.prep import OUT

dev = os.environ.get('B1_DEV', 'cuda' if torch.cuda.is_available() else 'cpu')
NINF = -np.inf


# ------------------------------------------------------------------ feasibility
def feas_k(m, DM):
    """m (...,) day means -> (..., 9) bool: n_L = k allowed."""
    net = 8 * (np.asarray(m, float) - U)
    k = np.arange(9)
    out = (-net[..., None] < DM * k) & (k > 0) & (k < 8)
    out[..., 0] = net >= 0
    out[..., 8] = (-net > 0) & (-net <= 8 * DM)
    return out


def feas_k_t(m, DM):
    net = 8 * (m - U)
    k = torch.arange(9, device=m.device)
    out = (-net[..., None] < DM * k) & (k > 0) & (k < 8)
    out[..., 0] = net >= 0
    out[..., 8] = (-net > 0) & (-net <= 8 * DM)
    return out


# ------------------------------------------------------------------ backward DP with F (numpy, one row, one stretch)
def dp_F(p1, okday, c0):
    """p1 (L, 2) = p(c_j = 1 | c_{j-1}); okday (L // 8, 9) allowed lows per day; stretch day-aligned, L % 8 == 0.
    Returns log beta (L + 1, 2, L + 1, 9) [c_prev, lows remaining, lows used today]."""
    L = len(p1)
    R = L + 1
    lb = np.full((L + 1, 2, R, 9), NINF)
    lb[L, :, 0, 0] = 0.
    lp1, lp0 = np.log(np.clip(p1, 1e-300, 1)), np.log(np.clip(1 - p1, 1e-300, 1))
    for j in range(L - 1, -1, -1):
        nx = lb[j + 1]
        last = j % 8 == 7
        ok = okday[j // 8]
        v1 = np.full((R, 9), NINF)                                     # take a low: (1, r - 1, k + 1)
        v0 = np.full((R, 9), NINF)                                     # take a high: (0, r, k)
        if last:
            v1[1:, :8] = np.where(ok[1:][None], nx[1, :-1, 0][:, None], NINF)
            v0[:, :] = np.where(ok[None], nx[0, :, 0][:, None], NINF)
        else:
            v1[1:, :8] = nx[1, :-1, 1:]
            v0[:, :] = nx[0]
        for c in (0, 1):
            lb[j, c] = np.logaddexp(lp1[j, c] + v1, lp0[j, c] + v0)
    return lb


def dp_draw(p1, okday, lb, c0, M, rng):
    L = len(p1)
    c, r, k = c0, M, 0
    out = np.zeros(L, int)
    for j in range(L):
        last = j % 8 == 7
        ok = okday[j // 8]
        nx = lb[j + 1]
        k1 = k + 1
        if r >= 1 and k1 <= 8 and (not last or ok[k1]):
            w1 = math.log(max(p1[j, c], 1e-300)) + nx[1, r - 1, 0 if last else k1]
        else:
            w1 = NINF
        if not last or ok[k]:
            w0 = math.log(max(1 - p1[j, c], 1e-300)) + nx[0, r, 0 if last else k]
        else:
            w0 = NINF
        mx = max(w0, w1)
        x = int(rng.random() < math.exp(w1 - mx) / (math.exp(w0 - mx) + math.exp(w1 - mx)))
        out[j] = x
        c = x
        if x:
            r -= 1
            k += 1
        if last:
            k = 0
    return out


def draw_stretch(p1, okday, c0, M, rng):
    """exact draw with exactly M lows (nearest feasible M if M has probability 0). Returns states, M used."""
    lb = dp_F(p1, okday, c0)
    feas = np.isfinite(lb[0, c0, :, 0])
    if not feas.any():
        raise RuntimeError('no feasible low count in stretch')
    Mu = M
    if not feas[M]:
        ok = np.nonzero(feas)[0]
        Mu = int(ok[np.argmin(np.abs(ok - M))])
    return dp_draw(p1, okday, lb, c0, Mu, rng), Mu


def pv_table(pm, q, dm):
    """p(c_j = 1 | c_{j-1}) (n, 2) from p_V (no d) with daily means dm."""
    X, pos, doy = x_of(q, 'V', dm)
    return pm.table(X, pos, doy)[:, :, 0]


# ------------------------------------------------------------------ the mixin
class B10Mix:
    """mode: 'TC' (P3 top -> M_b V -> states -> W_day), 'TS' (5b top), 'oracle' (real states), 'oracleS' (real M_b, DP states)."""

    def set_b10(self, mode, design, seed=0, wday=None, models=None, small=False):
        self.bmode, self.bdesign = mode, design
        self.site = site10()
        self.DM = self.site['DM']
        self.wnet, self.wname = wday if wday is not None else load_wday(design, small)
        self.bins = pickle.load(open(f'{OUT}/b10_bins.pkl', 'rb'))
        self.btab = {k: torch.tensor(v.b.fe, dtype=torch.float32, device=self.dev) for k, v in self.bins.items()}
        self.smodels = models or load_models()
        self.brng = np.random.default_rng(int(seed) + 101)
        self.bgen = torch.Generator(device=self.dev).manual_seed(int(seed) + 103)
        self.M_b = np.zeros((self.B, NBLK), int)
        self.bstats = dict(M_clip=0, M_infeasible=0, M_infeasible_absdiff=0, ts_forced=0, ts_forced_absdiff=0, ts_block_leftover=0,
                           ts_block_leftover_abs=0, days_infeasible=0, segments=0)
        self.ts_ess = []
        self.bsec = {}
        n3 = self.ts.hk[3].shape[1]
        self.c3 = torch.zeros(self.B, n3, dtype=torch.long, device=self.dev)
        self.nd = np.array([q['ndays'] for q in self.rep])
        if mode == 'TS':
            self.wl = tuple(w for w in self.wl if w != 'top')
        return self

    # ---------------- states
    def _blocks_states(self, k, dm, M, ctx_c0=0):
        q = self.rep[k]
        pm = self.smodels[('V', False)]
        p1 = pv_table(pm, q, dm)
        okd = feas_k(dm, self.DM)
        n = q['ndays'] * 8
        bad = np.nonzero(~okd[:q['ndays']].any(1))[0]
        if len(bad):
            print(f'B10 infeasible days row {k}: days {bad.tolist()} m_d {np.asarray(dm)[bad].round(4).tolist()} '
                  f'v_min {U - self.DM:.4f}', flush=True)
        c = np.zeros(n, int)
        c0 = ctx_c0
        for b in range(NBLK):
            a, e = B3[b], min(B3[b + 1], n)
            if e <= a:
                continue
            s, Mu = draw_stretch(p1[a:e], okd[a // 8:e // 8], c0, int(min(max(M[b], 0), e - a)), self.brng)
            if Mu != M[b]:
                self.bstats['M_infeasible'] += 1
                self.bstats['M_infeasible_absdiff'] += abs(Mu - int(M[b]))
            self.M_b[k, b] = Mu
            c[a:e] = s
            c0 = int(s[-1])
        return c

    def states_V(self):
        mm = self.smodels[('M', 'V')]
        T = self.T.cpu().numpy() / SU
        for k, q in enumerate(self.rep):
            nd = q['ndays']
            dm = self.ts.hk[24][k, :nd, 0].cpu().numpy().astype(float)
            L = np.array([min(B3[b + 1], nd * 8) - B3[b] for b in range(NBLK)], float)
            mu = mm.pred(block_feats(q, T[k], 'V', dm), L)
            raw = np.rint(mu + self.brng.choice(mm.res, size=len(mu)))
            M = np.clip(raw, 0, L).astype(int)
            self.bstats['M_clip'] += int((M != raw).sum())
            c = self._blocks_states(k, dm, M)
            self.c3[k, :len(c)] = torch.tensor(c, device=self.dev)

    def states_oracleS(self):
        for k, q in enumerate(self.rep):
            nd = q['ndays']
            dm = self.ts.hk[24][k, :nd, 0].cpu().numpy().astype(float)
            cr = (q['h'][3]['V'][:nd * 8] < CALM).astype(int)
            M = np.array([cr[B3[b]:min(B3[b + 1], nd * 8)].sum() for b in range(NBLK)])
            c = self._blocks_states(k, dm, M)
            self.c3[k, :len(c)] = torch.tensor(c, device=self.dev)

    def states_real(self):
        for k, q in enumerate(self.rep):
            nd = q['ndays']
            cr = (q['h'][3]['V'][:nd * 8] < CALM).astype(int)
            self.c3[k, :len(cr)] = torch.tensor(cr, device=self.dev)
            self.M_b[k] = [cr[B3[b]:min(B3[b + 1], nd * 8)].sum() for b in range(NBLK)]

    # ---------------- TS: budget and top weights
    def ts_budget(self):
        from b1.b9_state import block_dp as bdp
        pm = self.smodels[('S', False)]
        mm = self.smodels[('M', 'S')]
        T = self.T.cpu().numpy() / SU
        self.n_s = np.zeros((self.B, self.n6), int)
        self.ts_carry = np.zeros(self.B, int)
        for k, q in enumerate(self.rep):
            nd = q['ndays']
            X, pos, doy = x_of(q, 'S')
            P = pm.table(X, pos, doy)
            L = np.array([min(B3[b + 1], nd * 8) - B3[b] for b in range(NBLK)], float)
            mu = mm.pred(block_feats(q, T[k], 'S'), L)
            M = np.clip(np.rint(mu + self.brng.choice(mm.res, size=len(mu))), 0, L).astype(int)
            n = len(X)
            c = np.zeros(n, int)
            st = (0, 1)
            for b in range(NBLK):
                a, e = B3[b], min(B3[b + 1], n)
                s, fin = bdp(P[a:e], M[b], st[0], st[1], self.brng, 1)
                c[a:e] = s[0]
                st = fin[0]
            for j in range(self.n6):
                self.n_s[k, j] = c[48 * j:min(48 * j + 48, n)].sum()
        self.ts_prev_c = np.zeros(self.B, int)
        self._ts_prep()

    def _ts_prep(self):
        """p_V MLP inputs (static part) per (row, 3 h position), torch."""
        import copy
        pm = self.smodels[('V', False)]
        assert pm.model == 'mlp' and not pm.use_d
        n3 = self.ts.hk[3].shape[1]
        S = np.zeros((self.B, n3, 17), np.float32)
        for k, q in enumerate(self.rep):
            X, pos, doy = x_of(q, 'V', np.full(q['ndays'], CALM))
            n = len(X)
            S[k, :n] = pm._mlp_in(X, pos, doy, np.zeros(n, int), np.zeros(n))
        self._S = torch.tensor(S, device=self.dev)
        self._mu = torch.tensor(pm.mu[:2], dtype=torch.float32, device=self.dev)
        self._sd = torch.tensor(pm.sd[:2], dtype=torch.float32, device=self.dev)
        self._net = copy.deepcopy(pm.net).to(self.dev).float().eval()

    @torch.no_grad()
    def _pv_cands(self, j, days):
        """p(c=1 | c_prev) for the 48 positions of segment j under each candidate: (B, C, 48, 2)."""
        B, C = days.shape[:2]
        ld = torch.log(days.float().clamp_min(.1) / CALM)
        if j > 0:
            prev0 = torch.log(self.ts.hk[24][:, 6 * j - 1, 0].float().clamp_min(.1) / CALM)[:, None, None].expand(-1, C, 1)
        else:
            prev0 = ld[..., :1]
        ldp = torch.cat([prev0, ld[..., :-1]], -1)
        n3 = self._S.shape[1]
        jj = torch.arange(48 * j, 48 * j + 48, device=self.dev).clamp(max=n3 - 1)
        day = torch.arange(48, device=self.dev) // 8
        Xin = self._S[:, jj][:, None].expand(-1, C, -1, -1).clone()
        Xin[..., 0] = (ld[..., day] - self._mu[0]) / self._sd[0]
        Xin[..., 1] = (ldp[..., day] - self._mu[1]) / self._sd[1]
        out = []
        for c in (0., 1.):
            Xin[..., 14] = c
            out.append(torch.sigmoid(self._net(Xin).squeeze(-1)))
        return torch.stack(out, -1)

    @torch.no_grad()
    def _fwd_counts(self, p1, okd, c0, nlen):
        """exact log P(count = n) over the segment: p1 (B, C, 48, 2), okd (B, C, 6, 9), c0 (B,), nlen (B,) positions in the
        calendar year (<= 48, multiple of 8). Returns (B, C, 49) log probabilities."""
        B, C = p1.shape[:2]
        a = torch.zeros(B, C, 2, 49, 9, dtype=torch.float64, device=self.dev)
        a[torch.arange(B), :, torch.as_tensor(c0, device=self.dev), 0, 0] = 1.
        lsc = torch.zeros(B, C, dtype=torch.float64, device=self.dev)
        p1 = p1.double()
        okd = okd.double()
        for j in range(48):
            act = (j < nlen)[:, None]
            pc = p1[:, :, j]                                            # (B, C, 2)
            tot = a.sum(2)                                              # not used
            from_c = a                                                  # (B, C, 2, n, k)
            low = (from_c * pc[:, :, :, None, None]).sum(2)             # (B, C, n, k) -> move to (1, n+1, k+1)
            high = (from_c * (1 - pc)[:, :, :, None, None]).sum(2)
            na = torch.zeros_like(a)
            na[:, :, 1, 1:, 1:] = low[:, :, :-1, :-1]
            na[:, :, 0] = high
            if j % 8 == 7:
                ok = okd[:, :, j // 8]                                  # (B, C, 9)
                na = na * ok[:, :, None, None, :]
                na[..., 0] = na.sum(-1)
                na[..., 1:] = 0
            s = na.sum((2, 3, 4)).clamp_min(1e-300)
            na = na / s[..., None, None, None]
            lsc = lsc + torch.where(act, torch.log(s), torch.zeros_like(s))
            a = torch.where(act[..., None, None, None], na, a)
        cnt = a.sum(2)[..., 0]                                          # (B, C, 49)
        return torch.log(cnt.clamp_min(0)) + lsc[..., None]

    def top_logw(self, j, days):
        lw = super().top_logw(j, days)
        if getattr(self, 'bmode', None) != 'TS':
            return lw
        if not hasattr(self, 'n_s'):
            self.ts_budget()
        B, C = days.shape[:2]
        p1 = self._pv_cands(j, days)
        okd = feas_k_t(days.float(), self.DM)
        nlen = torch.tensor(np.minimum(self.nd * 8 - 48 * j, 48).clip(0), device=self.dev)
        lpc = self._fwd_counts(p1, okd, self.ts_prev_c, nlen)          # (B, C, 49)
        tgt = np.minimum(self.n_s[:, j] + self.ts_carry, nlen.cpu().numpy()).clip(0)
        self._ts_tgt = tgt
        ll = lpc[torch.arange(B), :, torch.tensor(tgt, device=self.dev)]  # (B, C)
        base = lw if lw is not None else torch.zeros(B, C, dtype=torch.float64, device=self.dev)
        out = base + ll
        dead = ~torch.isfinite(out).any(1)
        if dead.any():
            feas = torch.isfinite(lpc)
            ar = torch.arange(49, device=self.dev)
            dist = torch.where(feas, (ar[None, None] - torch.tensor(tgt, device=self.dev)[:, None, None]).abs(), torch.full_like(ar[None, None], 999).expand(B, C, 49))
            dmin = dist.min(-1).values                                   # (B, C)
            best = dmin == dmin.min(1, keepdim=True).values
            forced = torch.where(best, base, torch.full_like(base, NINF))
            out = torch.where(dead[:, None], forced, out)
        w = torch.softmax(out, 1)
        ess = 1 / (w ** 2).sum(1)
        self.ts_ess += ess[torch.isfinite(ess)].cpu().tolist()
        self._ts_dead = dead
        return out

    def top_unit4(self, j):
        super().top_unit4(j)
        if getattr(self, 'bmode', None) != 'TS':
            return
        days = self.ts.hk[24][:, 6 * j:6 * j + 6, 0]
        P1 = self._pv_cands(j, days[:, None]).double()[:, 0].cpu().numpy()     # (B, 48, 2)
        for k, q in enumerate(self.rep):
            nd = q['ndays']
            a, e = 48 * j, min(48 * j + 48, nd * 8)
            if e <= a:
                continue
            p1 = P1[k, :e - a]
            okd = feas_k(days[k, :(e - a) // 8].cpu().numpy().astype(float), self.DM)
            tgt = int(self._ts_tgt[k])
            s, Mu = draw_stretch(p1, okd, int(self.ts_prev_c[k]), tgt, self.brng)
            if Mu != tgt:
                self.bstats['ts_forced'] += 1
                self.bstats['ts_forced_absdiff'] += abs(Mu - tgt)
            self.c3[k, a:e] = torch.tensor(s, device=self.dev)
            self.ts_prev_c[k] = int(s[-1])
            diff = tgt - Mu
            last_in_block = j + 1 >= self.n6 or BLK6[j + 1] != BLK6[j]
            if last_in_block:
                if diff:
                    self.bstats['ts_block_leftover'] += 1
                    self.bstats['ts_block_leftover_abs'] += abs(diff)
                self.ts_carry[k] = 0
            else:
                self.ts_carry[k] = diff
        if j + 1 >= self.n6:
            c = self.c3.cpu().numpy()
            for k in range(self.B):
                n = self.nd[k] * 8
                self.M_b[k] = [c[k, B3[b]:min(B3[b + 1], n)].sum() for b in range(NBLK)]

    # ---------------- W_day
    def _ctx_day(self, i, rc, prev_v):
        ts = self.ts
        B = self.B
        nd = ts.hk[24].shape[1]
        m = ts.hk[24][:, i, 0]
        mp = ts.hk[24][:, max(i - 1, 0), 0]
        mn = ts.hk[24][:, min(i + 1, nd - 1), 0]
        last = torch.tensor(i + 1 >= self.nd, device=self.dev)
        mn = torch.where(last, m, mn)
        j6 = min(i // 6, ts.hk[144].shape[1] - 1)
        C = dict(m=m, mp=mp if i > 0 else m, mn=mn, m6=ts.m6raw[:, j6], s6=ts.s6raw[:, j6], ang=ts.doya[:, 24 * i + 12],
                 c=self.c3[:, 8 * i:8 * i + 8], rl=rc[0][:, 8 * i:8 * i + 8], ri=rc[1][:, 8 * i:8 * i + 8], rr=rc[2][:, 8 * i:8 * i + 8],
                 first=torch.full((B,), float(i == 0), device=self.dev), pl2=prev_v)
        return C

    def _draw(self, h, slot, t, rows, key, logw=None):
        """sample coarse / fine for the rows (bool mask) at a slot of token type t -> values in [0, 1] (B,). logw (B, NB): coarse weights."""
        out = torch.zeros(self.B, device=self.dev)
        if not rows.any():
            return out
        c, f = self.wnet.draw(h, slot, t, rows, self.bgen, logw)
        fe = self.btab[key]
        out[rows] = (fe[c, f] + fe[c, f + 1]) / 2
        return out

    @torch.no_grad()
    def wday_pass(self):
        t0 = time.time()
        ts = self.ts
        B = self.B
        DM = self.DM
        design = self.bdesign
        c3np = self.c3.cpu().numpy()
        n3 = c3np.shape[1]
        rl, ri, rr = np.ones((B, n3)), np.ones((B, n3)), np.zeros((B, n3))
        for k in range(B):
            n = self.nd[k] * 8
            a, b_, c_ = run_coords(c3np[k, :n])
            rl[k, :n], ri[k, :n], rr[k, :n] = np.minimum(a, 48), np.minimum(b_, 48), np.minimum(c_, 47)
        rc = [torch.tensor(x, dtype=torch.float32, device=self.dev) for x in (rl, ri, rr)]
        V3 = torch.zeros(B, n3, device=self.dev)
        prev_v = torch.zeros(B, 2, device=self.dev)
        key = {'cell': {0: 't', 1: 'ql', 2: 'qh'}, 'seg': {0: 't', 3: 'Pl', 4: 'Ph', 5: 'sl', 6: 'sh'}}[design]
        ndmax = int(self.nd.max())
        S = NS[design]
        for i in range(ndmax):
            C = self._ctx_day(i, rc, prev_v)
            c = C['c']
            nL = c.sum(1).float()
            net = 8 * (C['m'] - U)
            Dlo = torch.where(nL == 8, -net, torch.clamp(-net, min=0.))
            Dhi = torch.where(nL == 8, -net, DM * nL)
            v = torch.zeros(B, 8, device=self.dev)
            D = Dlo.clone()
            T = torch.zeros(B, 8, device=self.dev)
            h, typ = self.wnet.trunk(C, v, D, T, DM)
            rows = typ[:, 0] == 0
            lw = self.calm_logw(i, C, Dlo, Dhi, rows) if getattr(self, 'cq', None) else None
            t = self._draw(h, 0, 0, rows, 't', lw)
            D = torch.where(rows, Dlo + t * (Dhi - Dlo), Dlo)
            E = net + D
            lows_after = (c.flip(1).cumsum(1).flip(1) - c).float()
            highs_after = ((1 - c).flip(1).cumsum(1).flip(1) - (1 - c)).float()
            if design == 'cell':
                RD, RE = D.clone(), E.clone()
                for j in range(8):
                    h, typ = self.wnet.trunk(C, v, D, T, DM)
                    low = c[:, j] == 1
                    ql = self._draw(h, 1 + j, 1, typ[:, 1 + j] == 1, 'ql')
                    qh = self._draw(h, 1 + j, 2, typ[:, 1 + j] == 2, 'qh')
                    la = lows_after[:, j]
                    lo = torch.maximum(torch.full_like(RD, 1e-3), RD - DM * la)
                    hi = torch.minimum(torch.full_like(RD, DM), RD - 1e-3 * la)
                    dj = torch.where(la > 0, lo + ql * (hi - lo), RD)
                    ej = torch.where(highs_after[:, j] > 0, qh * RE, RE)
                    v[:, j] = torch.where(low, U - dj, U + ej)
                    RD = torch.where(low, RD - dj, RD)
                    RE = torch.where(low, RE, RE - ej)
            else:
                from b1.b10_wday import piece_id, piece_tensors
                ps, pl_, pst, pv = piece_tensors(c)
                lowlen = torch.where((pst == 1) & pv, pl_, torch.zeros_like(pl_)).float()
                Lr = lowlen.flip(1).cumsum(1).flip(1) - lowlen
                lowp = ((pst == 1) & pv).long()
                highp = ((pst == 0) & pv).long()
                nlow_after = (lowp.flip(1).cumsum(1).flip(1) - lowp).float()
                nhigh_after = (highp.flip(1).cumsum(1).flip(1) - highp).float()
                RD, RE = D.clone(), E.clone()
                for k in range(8):
                    h, typ = self.wnet.trunk(C, v, D, T, DM)
                    Pl = self._draw(h, 1 + k, 3, typ[:, 1 + k] == 3, 'Pl')
                    Ph = self._draw(h, 1 + k, 4, typ[:, 1 + k] == 4, 'Ph')
                    l = pl_[:, k].float()
                    lo = torch.maximum(1e-3 * l, RD - DM * Lr[:, k])
                    hi = torch.minimum(DM * l, RD - 1e-3 * Lr[:, k])
                    Tl = torch.where(nlow_after[:, k] > 0, lo + Pl * (hi - lo), RD)
                    Th = torch.where(nhigh_after[:, k] > 0, Ph * RE, RE)
                    isl = (pst[:, k] == 1) & pv[:, k]
                    ish = (pst[:, k] == 0) & pv[:, k]
                    T[:, k] = torch.where(isl, Tl, torch.where(ish, Th, torch.zeros_like(Tl)))
                    RD = torch.where(isl, RD - Tl, RD)
                    RE = torch.where(ish, RE - Th, RE)
                pid = piece_id(c)
                Tseg = T.gather(1, pid)
                startj = ps.gather(1, pid)
                lenj = pl_.gather(1, pid)
                R = torch.zeros(B, device=self.dev)
                for j in range(8):
                    h, typ = self.wnet.trunk(C, v, D, T, DM)
                    low = c[:, j] == 1
                    first = startj[:, j] == j
                    R = torch.where(first, Tseg[:, j], R)
                    left = (startj[:, j] + lenj[:, j] - 1 - j).float()
                    sl = self._draw(h, 9 + j, 5, typ[:, 9 + j] == 5, 'sl')
                    sh = self._draw(h, 9 + j, 6, typ[:, 9 + j] == 6, 'sh')
                    lo = torch.maximum(torch.full_like(R, 1e-3), R - DM * left)
                    hi = torch.minimum(torch.full_like(R, DM), R - 1e-3 * left)
                    x = torch.where(low, torch.where(left > 0, lo + sl * (hi - lo), R), torch.where(left > 0, sh * R, R))
                    v[:, j] = torch.where(low, U - x, U + x)
                    R = R - x
            ok = torch.tensor(i < self.nd, device=self.dev)
            V3[:, 8 * i:8 * i + 8] = torch.where(ok[:, None], v, torch.zeros_like(v))
            if getattr(self, 'cq', None):
                self.calm_push(i, V3)
            prev_v = torch.where(ok[:, None], v[:, 6:], prev_v)
        self.bsec['wday'] = time.time() - t0
        self._fill_levels(V3)

    # ---------------- TC-q: calm lookahead on the day token
    def calm_setup(self, qn, tau, eps, carry=True):
        """qn: dict F (future day score, no D) and C (current day score given D, t), categorical over 0..96 score units."""
        self.cq = dict(F=qn['F'], C=qn['C'], tau=tau, eps=int(eps), carry=carry)
        self.cq_dead = torch.zeros(self.B, NBLK, device=self.dev)
        self.cq_dev = torch.zeros(self.B, device=self.dev)            # carried deviation (actual - T) of the earlier blocks
        self.cq_lex = torch.zeros(self.B, device=self.dev)
        self.cq_ncand = []

    def _qfeat(self, m, mp, mn, nL, ang, m6, s6):
        lg = lambda x: torch.log(x.clamp_min(.1) / U)
        return torch.stack([lg(m), lg(mp), lg(mn), nL / 8, torch.sin(ang), torch.cos(ang), (m6 - 5) / 3, s6 / 3], -1)

    def _day_feats_all(self, days):
        ts = self.ts
        nd = ts.hk[24].shape[1]
        dd = torch.as_tensor(days, device=self.dev)
        m = ts.hk[24][:, dd, 0]
        mp = ts.hk[24][:, (dd - 1).clamp_min(0), 0]
        mn = ts.hk[24][:, (dd + 1).clamp(max=nd - 1), 0]
        nL = self.c3[:, :nd * 8].reshape(self.B, nd, 8).sum(-1).float()[:, dd]
        j6 = (dd // 6).clamp(max=ts.hk[144].shape[1] - 1)
        return self._qfeat(m, mp, mn, nL, ts.doya[:, dd * 24 + 12], ts.m6raw[:, j6], ts.s6raw[:, j6])

    @torch.no_grad()
    def _block_suffix(self, blk):
        a, e = BSEG[blk] * 6, min(BSEG[blk + 1] * 6, self.ts.hk[24].shape[1])
        days = list(range(a, e))
        X = self._day_feats_all(days)                                   # (B, n, 8)
        P = torch.softmax(self.cq['F'](X), -1).double()                 # (B, n, 97)
        inyr = torch.tensor(days, device=self.dev)[None] < torch.tensor(self.nd, device=self.dev)[:, None]
        d0 = torch.zeros_like(P)
        d0[..., 0] = 1
        P = torch.where(inyr[..., None], P, d0)
        suf = [None] * (len(days) + 1)
        R = torch.ones(self.B, 1, dtype=torch.float64, device=self.dev)
        suf[len(days)] = R
        for k in range(len(days) - 1, -1, -1):
            L = R.shape[1] + 96
            R = torch.fft.irfft(torch.fft.rfft(R, L) * torch.fft.rfft(P[:, k], L), L).clamp_min(0)
            R = R / R.sum(1, keepdim=True)
            suf[k] = R
        self.cq_blk = (blk, a, suf)
        self.cq_lex.zero_()
        self.cq_T = self.T[:, blk].to(self.dev).float() - (self.cq_dev if self.cq['carry'] else 0)

    @torch.no_grad()
    def calm_logw(self, i, C, Dlo, Dhi, rows):
        blk = int(BLK6[min(i // 6, 60)])
        if getattr(self, 'cq_blk', (None,))[0] != blk:
            self._block_suffix(blk)
        _, a, suf = self.cq_blk
        R = suf[i - a + 1]                                              # (B, L) remaining days of the block
        cR = torch.cat([torch.zeros(self.B, 1, dtype=torch.float64, device=self.dev), R.cumsum(1)], 1)
        fe = self.btab['t']
        tc = fe[:, NB // 2]                                             # coarse-bin representative (fine-bin median edge)
        D = Dlo[:, None] + tc[None] * (Dhi - Dlo)[:, None]              # (B, 32)
        nL = C['c'].sum(1).float()
        base = self._qfeat(C['m'], C['mp'], C['mn'], nL, C['ang'], C['m6'], C['s6'])
        X = torch.cat([base[:, None].expand(-1, NB, -1), (D / (8 * self.DM))[..., None], tc[None, :, None].expand(self.B, -1, -1)], -1)
        A = torch.softmax(self.cq['C'](X), -1).double()                 # (B, 32, 97)
        eps = self.cq['eps']
        need = (self.cq_T - self.cq_lex)[:, None].double() - torch.arange(97, device=self.dev)[None].double()   # (B, 97): T - lex - s
        lo = (need - eps).round().long().clamp(0, R.shape[1])
        hi = (need + eps).round().long().clamp(-1, R.shape[1] - 1)
        W = torch.where(hi >= lo, cR.gather(1, hi + 1) - cR.gather(1, lo), torch.zeros_like(need))   # (B, 97)
        P = (A * W[:, None]).sum(-1)                                   # (B, 32)
        lw = torch.log(P.clamp_min(0))
        tau = self.cq['tau']
        if tau > 0:
            m = lw.max(1, keepdim=True).values
            lw = torch.where(lw < m + math.log(tau), torch.full_like(lw, NINF), lw)
        dead = rows & ~torch.isfinite(lw).any(1)
        if dead.any():
            # least deviation: distance of the window to the support of acc + R
            Rlo = torch.zeros(self.B, device=self.dev)
            Rhi = (R > 1e-12).double().cumsum(1).argmax(1).float()
            mean_s = (A * torch.arange(97, device=self.dev).double()).sum(-1)       # (B, 32)
            tot_lo = self.cq_lex[:, None] + mean_s.float() + Rlo[:, None]
            tot_hi = self.cq_lex[:, None] + mean_s.float() + Rhi[:, None]
            dev_ = torch.maximum(self.cq_T[:, None] - eps - tot_hi, tot_lo - self.cq_T[:, None] - eps).clamp_min(0)
            best = dev_ == dev_.min(1, keepdim=True).values
            lw = torch.where(dead[:, None], torch.where(best, 0., NINF).double(), lw)
            self.cq_dead[dead, blk] += 1
        self.cq_ncand.append(float(torch.isfinite(lw[rows]).double().sum(1).mean()) if rows.any() else 0.)
        return lw

    def calm_push(self, i, V3):
        v = V3[:, 8 * i:8 * i + 8]
        s = (self.sc.s_t(v, self.ctx3[:, 8 * i:8 * i + 8]) * self.cal3[:, 8 * i:8 * i + 8]).float().sum(1)
        self.cq_lex += s
        blk = int(BLK6[min(i // 6, 60)])
        if i + 1 == min(BSEG[blk + 1] * 6, self.ts.hk[24].shape[1]):
            self.cq_dev += self.cq_lex - self.T[:, blk].to(self.dev).float()

    def _fill_levels(self, V3):
        ts = self.ts
        n3 = ts.hk[3].shape[1]
        ts.hk[3][:, :, 0] = V3[:, :n3]
        V6 = V3[:, :n3 // 2 * 2].reshape(self.B, -1, 2)
        n6h = ts.hk[6].shape[1]
        ts.hk[6][:, :, 0] = V6.mean(-1)[:, :n6h]
        V12 = V3[:, :n3 // 4 * 4].reshape(self.B, -1, 4)
        n12 = ts.hk[12].shape[1]
        ts.hk[12][:, :, 0] = V12.mean(-1)[:, :n12]
        # share features (channel 3) as w_split4 writes them: |f - .5|, f = child a / (a + b)
        sh = lambda a, b: torch.where(a + b > 0, (a / (a + b).clamp_min(1e-6) - .5).abs(), torch.zeros_like(a))
        f3 = sh(V3[:, 0::2][:, :n6h], V3[:, 1::2][:, :n6h])
        ts.hk[3][:, 0:2 * n6h:2, 3] = f3
        ts.hk[3][:, 1:2 * n6h:2, 3] = f3
        V6m = ts.hk[6][..., 0]
        f6 = sh(V6m[:, 0::2][:, :n12], V6m[:, 1::2][:, :n12])
        ts.hk[6][:, 0:2 * n12:2, 3] = f6
        ts.hk[6][:, 1:2 * n12:2, 3] = f6
        V12m = ts.hk[12][..., 0]
        n24 = ts.hk[24].shape[1]
        f12 = sh(V12m[:, 0::2][:, :n24], V12m[:, 1::2][:, :n24])
        ts.hk[12][:, 0:2 * n24:2, 3] = f12
        ts.hk[12][:, 1:2 * n24:2, 3] = f12
        # construction checks (7.1)
        cal = torch.arange(n3, device=self.dev)[None] < torch.tensor(self.nd * 8, device=self.dev)[:, None]
        mism = ((V3[:, :n3] < U).long() != self.c3[:, :n3]) & cal
        dm = V3[:, :n3 // 8 * 8].reshape(self.B, -1, 8).mean(-1)
        dcal = torch.arange(dm.shape[1], device=self.dev)[None] < torch.tensor(self.nd, device=self.dev)[:, None]
        derr = ((dm - ts.hk[24][:, :dm.shape[1], 0]).abs() * dcal).max()
        self.bstats['state_mismatch'] = int(mism.sum())
        self.bstats['day_sum_maxerr'] = float(derr) * 8
        self.bstats['segments'] = int(cal.sum())

    @torch.no_grad()
    def k_pass(self):
        t0 = time.time()
        for s in (3, 4, 5):
            kp = SPL[s][1]
            for i in range(n_of(kp, self.H)):
                j6 = i * kp // 144
                self.cur_blk = int(BLK6[min(j6, 60)])
                self.cur = (j6, i if s == 5 else None)
                self.k_split(f'K{s}', i)
        self.bsec['k'] = time.time() - t0

    def lower_b10(self):
        t0 = time.time()
        if self.bmode == 'TC':
            self.states_V()
        elif self.bmode == 'oracleS':
            self.states_oracleS()
        elif self.bmode == 'oracle':
            self.states_real()
        self.bsec['states'] = time.time() - t0
        self.wday_pass()
        self.k_pass()

    def skeleton(self, start_s=0):
        """P3's top pass (unchanged; TS: 5b weights, no top calm lookahead), then the B10 lower levels."""
        from b1.b4core import block_range  # noqa
        t0 = time.time()
        for j in range(self.n6):
            blk = int(BLK6[j])
            self.cur_blk = blk
            if j == BSEG[blk]:
                self.block_quantile(blk)
                if 'top' in self.wl:
                    self.look.begin('top', blk, self.T)
            self.top_unit4(j)
            for typ, ids in (('K1', [j]), ('K2a', [2 * j, 2 * j + 1]), ('K2b', [2 * j, 2 * j + 1])):
                for i in ids:
                    self.k_split(typ, i)
        self.bsec['top'] = time.time() - t0
        self.set_run()
        self.lower_b10()

    def b10report(self):
        r = dict(self.bstats, sec=dict(self.bsec), wday=self.wname)
        if getattr(self, 'cq', None):
            r['calm_dead'] = float(self.cq_dead.sum())
            r['calm_dead_rows_frac'] = float((self.cq_dead.sum(1) > 0).double().mean())
            r['calm_dead_per_year'] = self.cq_dead.sum(1).cpu().tolist()
            r['calm_cand_mean'] = float(np.mean(self.cq_ncand)) if self.cq_ncand else None
        if self.ts_ess:
            e = np.array(self.ts_ess)
            r['ts_ess'] = dict(p50=float(np.median(e)), p10=float(np.percentile(e, 10)), mean=float(e.mean()))
        return r


def make10(base):
    class G10(B10Mix, base):
        pass

    G10.__name__ = f'B10_{base.__name__}'
    return G10
