"""B9 generation: state sequence first, values follow (sections 5, 6, 8, 9).

StateMix (mixin before a Gen6 subclass):
  mode 'oracle'  c = the source year's real states (diagnostic)
       'VS'      after the top pass: M_b (V version, from the generated daily means and T_b), states by the exact block DP
                 with p_V (daily means of the generated year)
       'SF'      before the top pass: M_b (S version) and states with p_S; top candidates weighted by the state likelihood
                 prod_j p_V(c_j | c_{j-1}, d_{j-1}, x_j(candidate)) and candidates breaking the necessary condition excluded
                 (a whole-low day needs mean < CALM, a whole-high day mean >= CALM); no calm lookahead on the top level
  mask (section 6), every wind split: bins whose children break the state are removed before the draw
       6 h -> 3 h  exact: child < CALM  <=>  its state is low
       12 h -> 6 h, 1 d -> 12 h: the child mean must lie in the feasible set of its state pattern: whole-low -> < CALM,
                 whole-high -> >= CALM, mixed -> some split with the next level's share range gives children in their sets
                 (share range = min..max of the real train shares of that level). Grid of 0.01 m/s.
       calm pruning (tau) is taken among the mask-valid bins; no valid bin = dead end (whole year re-generated, RetryMix).
  calm lookahead q (section 9): q nets with one more input, the share of low 3 h segments under the segment
       (LookState). VS: top level keeps P3's q (states not known yet), the passes below use the column's own q.
python -m b1.b9_gen grun COL PART [NPART]   200 train calendar years, no calm, for the column's q -> b9_grun_{COL}_{PART}.npz
"""
import math
import os
import pickle
import sys
import time

import numpy as np
import torch

import b1.b6_gen as G6
from b1.b3core import NB, children
from b1.b4_gen import BLK6
from b1.b4core import BSEG, NBLK, SU, lgather, qfeat
from b1.b6core import build6, m_t
from b1.b6p import LookTol
from b1.b8_gen import make_retry
from b1.b9_low import build9, set_c3
from b1.b9_state import DCAP, B3, MModel, StateModel, block_dp, block_feats, x_of  # noqa: F401  (pickle)
from b1.core import CALM, SPL, n_of
from b1.prep import OUT

dev = G6.dev
NINF = float('-inf')
DV, VMAX = 0.01, 60.
NG = int(VMAX / DV) + 1
USE_D = False
import b1.b8_gen as _B8
_B8.MAXTRY = int(os.environ.get('B9_MAXTRY', 20))                      # user decision: state models without the duration input
COLS = {'oracle': dict(mode='oracle', low='m'), 'VS-m': dict(mode='VS', low='m'), 'VS-t': dict(mode='VS', low='t'),
        'SF-m': dict(mode='SF', low='m'), 'SF-t': dict(mode='SF', low='t')}


# ------------------------------------------------------------------ feasibility tables
def share_range():
    from b1.b4_prep import load
    D = load()
    out = {}
    for s in (3, 4, 5):
        f = []
        for q in D['tr']:
            kp = SPL[s][1]
            ok = q['h'][kp]['V'] > 0
            f.append(q['f'][s]['fw'][ok])
        f = np.concatenate(f)
        out[s] = (float(f.min()), float(f.max()))
    return out


def feas_tables(rng_s):
    v = np.arange(NG) * DV
    F3 = np.stack([v >= CALM, v < CALM])                          # [c, grid]

    def lift(Fc, s, nbit):
        lo, hi = rng_s[s]
        g = np.linspace(lo, hi, 201)
        n = Fc.shape[0]
        out = np.zeros((n * n, NG), bool)
        ia = np.clip(np.rint(2 * v[:, None] * g[None] / DV), 0, NG - 1).astype(int)
        ib = np.clip(np.rint(2 * v[:, None] * (1 - g[None]) / DV), 0, NG - 1).astype(int)
        for ca in range(n):
            for cb in range(n):
                out[ca + n * cb] = (Fc[ca][ia] & Fc[cb][ib]).any(1)
        return out

    F6 = lift(F3, 5, 1)                                            # code = c0 + 2 c1
    F12 = lift(F6, 4, 2)                                           # code = c0 + 2 c1 + 4 c2 + 8 c3
    F24 = lift(F12, 3, 4)
    return {3: F3, 6: F6, 12: F12, 24: F24}


def dist_table(F):
    """distance (m/s) from each grid value to the nearest feasible grid value, per pattern code."""
    out = np.full(F.shape, VMAX)
    g = np.arange(F.shape[1])
    for k in range(F.shape[0]):
        ok = np.nonzero(F[k])[0]
        if len(ok):
            j = np.clip(np.searchsorted(ok, g), 1, len(ok) - 1)
            out[k] = np.minimum(np.abs(g - ok[j - 1]), np.abs(g - ok[j])) * DV
            if len(ok) == 1:
                out[k] = np.abs(g - ok[0]) * DV
    return out


def load_feas():
    f = f'{OUT}/b9_feas.pkl'
    if os.path.exists(f):
        R = pickle.load(open(f, 'rb'))
    else:
        r = share_range()
        R = dict(F=feas_tables(r), share=r)
    if 'Dt' not in R:
        R['Dt'] = {K: dist_table(R['F'][K]) for K in (6, 12)}
        tmp = f'{f}.{os.getpid()}'
        pickle.dump(R, open(tmp, 'wb'))
        os.replace(tmp, f)
    return R


def gidx(v):
    return (v / DV).round().clamp(0, NG - 1).long()


# ------------------------------------------------------------------ lookahead with the state input
def lowfrac_idx(ts, K, idx):
    """idx (B, ...) absolute segment index at level K -> share of low 3 h segments under it."""
    B = idx.shape[0]
    sh = idx.shape
    m = K // 3
    n3 = ts.c3.shape[1]
    ii = idx.reshape(B, -1)
    a, e = (ii * m).clamp(0, n3), ((ii + 1) * m).clamp(0, n3)
    s = ts.c3cs.gather(1, e) - ts.c3cs.gather(1, a)
    return torch.where(e > a, s / (e - a).clamp_min(1).float(), torch.zeros_like(s)).reshape(sh)


class LookState(LookTol):
    use_state = False

    def qd(self, K, v, l, r, idx):
        doy, hod, m6, s6, _, _ = self.g.ctxK(K, idx)
        X = qfeat(K, v.double(), l.double(), r.double(), doy, hod, m6, s6)
        if self.use_state:
            X = torch.cat([X, lowfrac_idx(self.g.ts, K, idx).double()[..., None]], -1)
        lp = self.qn[K].dist(X)
        if K <= 24:
            ok = self.g.in_cal(K, idx)
            d0 = torch.full_like(lp, NINF)
            d0[..., 0] = 0.
            lp = torch.where(ok[..., None], lp, d0)
        return lp


def qnet10(K, kind='cat'):
    from b1.b4core import QNet
    n = QNet(K, kind)
    n.net[0] = torch.nn.Linear(10, n.net[0].out_features)
    return n


def load_q9(col, dev_=None):
    dv = dev_ or dev
    ck = torch.load(f'{OUT}/b9_q_{col}.pt', map_location=dv)
    out = {}
    for K, c in ck.items():
        n = qnet10(K, c['kind']).to(dv).eval()
        n.load_state_dict(c['sd'])
        n.sigma = c['sigma']
        out[K] = n
    return out


# ------------------------------------------------------------------ state mixin
class StateMix:
    def set_state(self, mode, models, feas, low='m', qn_low=None, seed=0):
        self.smode, self.smodels, self.slow = mode, models, low
        self.F = {K: torch.tensor(v, device=self.dev) for K, v in feas['F'].items()}
        self.Dt = {K: torch.tensor(v, dtype=torch.float32, device=self.dev) for K, v in feas['Dt'].items()}
        self.dlog = {3: [], 4: [], 5: []}                   # dead ends: (|p - CALM|, signed p - CALM, type 0 all high / 1 all low / 2 mixed)
        self.alog = {3: [], 4: [], 5: []}                   # all splits, same quantities (subsample)
        self.qn_low = qn_low
        self.srng = np.random.default_rng(int(seed) + 17)
        self.mdead = {3: 0, 4: 0, 5: 0}
        self.mdead_row = torch.zeros(self.B, 3, device=self.dev)       # mask dead ends per synthetic year and level (W3, W4, W5)
        self.mexcl = {3: 0., 4: 0., 5: 0.}
        self.mexcl_n = {3: 0, 4: 0, 5: 0}
        self.top_excl = [0., 0]
        self.top_allx = 0
        self.sstats = dict(M_clip=0, infeasible_days=0, days=0)
        self.M_b = np.zeros((self.B, NBLK), int)
        self.sess = []
        n3 = self.ts.hk[3].shape[1]
        self.nd3 = torch.tensor([q['ndays'] * 8 for q in self.rep], device=self.dev)
        self.scal3 = (torch.arange(n3, device=self.dev)[None] < self.nd3[:, None])
        set_c3(self.ts, torch.zeros(self.B, n3, device=self.dev))
        return self

    # ---------------- states
    def _put_states(self, C):
        n3 = self.ts.hk[3].shape[1]
        c3 = torch.zeros(self.B, n3, device=self.dev)
        for k, c in enumerate(C):
            c3[k, :len(c)] = torch.tensor(c, dtype=torch.float32, device=self.dev)
        set_c3(self.ts, c3)

    def sample_states(self, kind):
        pm = self.smodels[(kind, USE_D)]
        mm = self.smodels[('M', kind)]
        T = self.T.cpu().numpy() / SU
        C = []
        for k, q in enumerate(self.rep):
            nd = q['ndays']
            dm = self.ts.hk[24][k, :nd, 0].cpu().numpy().astype(float) if kind == 'V' else None
            X, pos, doy = x_of(q, kind, dm)
            P = pm.table(X, pos, doy)
            L = np.array([min(B3[b + 1], nd * 8) - B3[b] for b in range(NBLK)], float)
            F = block_feats(q, T[k], kind, dm)
            mu = mm.pred(F, L)
            raw = np.rint(mu + self.srng.choice(mm.res, size=len(mu)))
            M = np.clip(raw, 0, L).astype(int)
            self.sstats['M_clip'] += int((M != raw).sum())
            self.M_b[k] = M
            n = len(X)
            c = np.zeros(n, int)
            st = (0, 1)
            for b in range(NBLK):
                a, e = B3[b], min(B3[b + 1], n)
                s, fin = block_dp(P[a:e], M[b], st[0], st[1], self.srng, 1)
                c[a:e] = s[0]
                st = fin[0]
            C.append(c)
        self._put_states(C)
        if kind == 'V':
            self._day_check()
        return C

    def real_states(self):
        self._put_states([(q['h'][3]['V'][:q['ndays'] * 8] < CALM).astype(int) for q in self.rep])
        c = self.ts.c3
        self.M_b = np.stack([[int(c[k, B3[b]:min(B3[b + 1], int(self.nd3[k]))].sum()) for b in range(NBLK)] for k in range(self.B)])
        self._day_check()

    def _day_check(self):
        """days whose (known) mean is infeasible for their 8-state pattern (would end in a dead end at 1 d -> 12 h)."""
        nd = self.nd3 // 8
        D = self.ts.hk[24][..., 0]
        n = D.shape[1]
        c = self.ts.c3[:, :n * 8].reshape(self.B, n, 8).long()
        code = (c * (2 ** torch.arange(8, device=self.dev))).sum(-1)
        ok = self.F[24][code, gidx(D)]
        cal = torch.arange(n, device=self.dev)[None] < nd[:, None]
        self.sstats['infeasible_days'] += int((~ok & cal).sum())
        self.sstats['days'] += int(cal.sum())

    def skeleton(self, *a, **k):
        if self.smode == 'SF':
            self.sample_states('S')
            if self.qn_low is not None:
                self.look.qn = self.qn_low
                self.look.use_state = True
        elif self.smode == 'oracle':
            self.real_states()
        t0 = time.time()
        r = super().skeleton(*a, **k)
        if os.environ.get('B9_DEBUG'):
            lv = {kk: v['dead'] for kk, v in self.wst.items()}
            print('  skeleton', 'sub' if getattr(self, '_is_sub', False) else 'main', f'{time.time() - t0:.0f}s', 'B', self.B,
                  'dead rows', int((self.dead_blk.sum(1) > 0).sum()), 'dead by level', lv, self.sreport(), flush=True)
        return r

    def set_run(self):
        super().set_run()
        if self.smode == 'VS':
            self.sample_states('V')
        if self.qn_low is not None and getattr(self, 'look', None) is not None:
            self.look.qn = self.qn_low
            self.look.use_state = True

    # ---------------- SF top weights
    def _top_prep(self):
        """p_V (MLP, no d) inputs per (row, 3 h position): static part + the two day-mean slots filled per candidate."""
        pm = self.smodels[('V', USE_D)]
        assert pm.model == 'mlp' and not pm.use_d
        from b1.b9_state import cd_of
        n3 = self.ts.hk[3].shape[1]
        c3 = self.ts.c3.cpu().numpy().astype(int)
        S = np.zeros((self.B, n3, 17), np.float32)
        for k, q in enumerate(self.rep):
            X, pos, doy = x_of(q, 'V', np.full(q['ndays'], CALM))
            n = len(X)
            cp, dp = cd_of(c3[k, :n])
            S[k, :n] = pm._mlp_in(X, pos, doy, cp, np.log(dp))
        self._S = torch.tensor(S, device=self.dev)
        self._mu = torch.tensor(pm.mu[:2], dtype=torch.float32, device=self.dev)
        self._sd = torch.tensor(pm.sd[:2], dtype=torch.float32, device=self.dev)
        import copy
        self._net = copy.deepcopy(pm.net).to(self.dev).float().eval()

    def top_logw(self, j, days):
        lw = super().top_logw(j, days)
        if self.smode != 'SF':
            return lw
        if not hasattr(self, '_S'):
            self._top_prep()
        B, C = days.shape[:2]
        d = days.double()
        ld = torch.log(d.clamp_min(.1) / CALM)                       # (B, C, 6)
        if j > 0:
            prev0 = torch.log(self.ts.hk[24][:, 6 * j - 1, 0].double().clamp_min(.1) / CALM)[:, None, None].expand(-1, C, 1)
        else:
            prev0 = ld[..., :1]
        ldp = torch.cat([prev0, ld[..., :-1]], -1)
        a = 48 * j
        n3 = self.ts.c3.shape[1]
        jj = torch.arange(a, a + 48, device=self.dev).clamp(max=n3 - 1)
        day = torch.arange(48, device=self.dev) // 8
        x1 = ((ld[..., day].float() - self._mu[0]) / self._sd[0])
        x2 = ((ldp[..., day].float() - self._mu[1]) / self._sd[1])
        Xin = self._S[:, jj][:, None].expand(-1, C, -1, -1).clone()
        Xin[..., 0], Xin[..., 1] = x1, x2
        with torch.no_grad():
            z = self._net(Xin).squeeze(-1).double()
        c = self.ts.c3[:, jj].double()[:, None]
        ll = c * torch.nn.functional.logsigmoid(z) + (1 - c) * torch.nn.functional.logsigmoid(-z)
        inc = (jj[None] < self.nd3[:, None]) & (torch.arange(a, a + 48, device=self.dev)[None] < n3)
        ll = (ll * inc[:, None].double()).sum(-1)
        # necessary condition per day (B9_TOPF24=1: whole-day feasibility of the 8-state pattern, same tables as below)
        cd = self.ts.c3[:, jj].reshape(B, 6, 8)
        dcal = inc.reshape(B, 6, 8).all(-1)
        if os.environ.get('B9_TOPF24'):
            code = (cd.long() * (2 ** torch.arange(8, device=self.dev))).sum(-1)              # (B, 6)
            badd = ~self.F[24][code[:, None].expand(-1, C, -1), gidx(d.float())]
        else:
            sm = cd.sum(-1)
            badd = ((sm[:, None] == 8) & (d >= CALM)) | ((sm[:, None] == 0) & (d < CALM))
        badd = badd & dcal[:, None]
        nbad = badd.sum(-1)                                                                    # (B, C) bad days per candidate
        bad = nbad > 0
        allx = bad.all(1)
        self.top_excl[0] += float(bad.double().mean(1).sum())
        self.top_excl[1] += B
        self.top_allx += int(allx.sum())
        ll = torch.where(bad & ~allx[:, None], torch.full_like(ll, NINF), ll - 1e4 * nbad.double() * allx[:, None].double())
        return ll if lw is None else lw + ll

    def choose(self, lvl, lp, logw=None, exc=None, dev_=None):
        if lvl == 'top' and self.smode == 'SF':
            tot = lp + (logw if logw is not None else 0.)
            p = torch.softmax(torch.where(torch.isfinite(tot).any(1, keepdim=True), tot, torch.zeros_like(tot)), -1)
            self.sess += (1 / (p ** 2).sum(1)).tolist()
        return super().choose(lvl, lp, logw, exc, dev_)

    # ---------------- mask
    def child_viol(self, s, ka, ia, v):
        """v (B, C) candidate child means of child ia (level ka) -> violation >= 0 (0 = consistent with the state)."""
        m = ka // 3
        n3 = self.ts.c3.shape[1]
        idx = (ia * m + torch.arange(m, device=self.dev)).clamp(max=n3 - 1)
        c = self.ts.c3[:, idx].long()
        free = ~self.scal3[:, idx].all(1)
        if ka == 3:
            lowc = (c[:, :1] == 1)
            vi = torch.where(lowc, (v - CALM + 1e-4).clamp_min(0), (CALM - v).clamp_min(0))
        else:
            code = (c * (2 ** torch.arange(m, device=self.dev))).sum(1)
            vi = self.Dt[ka][code[:, None], gidx(v)]
        return vi.masked_fill(free[:, None], 0.)

    # ---------------- exact one-level-down feasibility (B9_EXACT=1): a candidate child value is valid if some token of
    # the next split (its actual mu, sigma from M and the bin values) gives grandchildren consistent with the state
    def m_cand(self, kp, i, p, pL, pR):
        """M's mu, sigma for parent i (level kp) with value p (B, C) and neighbours pL, pR (B, C)."""
        import b1.b6_m as BM
        ts, m, st = self.ts, self.M, self.sst
        B, C = p.shape
        per = 24 // kp
        day = min(i // per, ts.hk[24].shape[1] - 1)
        tc = min(i * kp + kp // 2, ts.doyi.shape[1] - 1)
        a = 2 * math.pi * (ts.doyi[:, tc].double() * 24 + (tc % 24)) / (24 * 365.25)
        seg = min(day // 6, ts.m6raw.shape[1] - 1)
        vm, ds, sl = st['v_mean'], st['d_std'], st['sig_l'][str(kp)]
        X = torch.zeros(B, C, m.nf, dtype=torch.float32, device=self.dev)
        X[..., BM.LEVELS.index(kp)] = 1
        X[..., 3 + BM.SLOT0[kp] + i % per] = 1
        X[..., 10:14] = torch.stack([torch.sin(a), torch.cos(a), torch.sin(2 * a), torch.cos(2 * a)], 1).float()[:, None]
        X[..., 14] = p / vm
        X[..., 15] = (ts.hk[24][:, day, 0] / vm)[:, None]
        X[..., 16] = (ts.m6raw[:, seg] / vm)[:, None]
        X[..., 17] = (ts.s6raw[:, seg] / ds)[:, None]
        X[..., 18], X[..., 19], X[..., 20] = (p - pL) / sl, (pR - p) / sl, (pL - 2 * p + pR) / sl
        if m.mv >= 2:
            X[..., 21:49] = (X[..., 3:10, None] * X[..., None, 10:14]).reshape(B, C, 28)
        fb = torch.where(p > 0, .5 - (pR - pL) / (16 * p.clamp_min(1e-6)), torch.full_like(p, .5)).clamp(.05, .95)
        with torch.no_grad():
            mu, ls = m(X.view(B * C, -1), torch.log(fb / (1 - fb)).view(-1))
        return mu.view(B, C), ls.exp().view(B, C)

    def exact_viol(self, s, ka, ia, v, pL, pR):
        """min over the next split's bins of the grandchildren's violation, for candidate child values v (B, C)."""
        mu, sg = self.m_cand(ka, ia, v, pL, pR)
        z = self.mid[f'W{s + 1}'].reshape(-1).double()
        out = torch.empty_like(v)
        k2 = ka // 2
        for c0 in range(0, v.shape[1], 256):
            sl_ = slice(c0, c0 + 256)
            vv = v[:, sl_].double()
            f = torch.sigmoid(mu[:, sl_, None].double() + sg[:, sl_, None].double() * z[None, None])
            f = torch.where(vv[..., None] > 0, f, torch.full_like(f, .5))
            g1, g2 = (2 * vv[..., None] * f).float(), (2 * vv[..., None] * (1 - f)).float()
            Bc = g1.shape[1] * g1.shape[2]
            e1 = self.child_viol(s + 1, k2, 2 * ia, g1.reshape(g1.shape[0], -1))
            e2 = self.child_viol(s + 1, k2, 2 * ia + 1, g2.reshape(g2.shape[0], -1))
            out[:, sl_] = (e1 + e2).view(g1.shape).min(-1).values
        return out

    def exact2_viol(self, ia, v, pL, sib, pR, NG2=64):
        """1 d -> 12 h, two levels down: violation of 12 h candidate values v (B, C) of child ia: min over W4 bins
        (32 coarse x 3 fine) of the exact W5 violations of the two 6 h grandchildren. Computed on a grid of NG2 values per row
        (the violation depends on v only: sibling = 2 p - v) and read back conservatively (max of the two grid neighbours).
        pL / pR: neighbours of the child (B,) or None (-> v); sib: function v -> sibling value."""
        B = v.shape[0]
        lo, hi = v.min(1, keepdim=True).values, v.max(1, keepdim=True).values
        g = lo + (hi - lo).clamp_min(1e-6) * torch.linspace(0, 1, NG2, device=self.dev)[None]
        L = pL[:, None].expand_as(g) if pL is not None else g
        R = pR[:, None].expand_as(g) if pR is not None else g
        sb = sib(g)
        left_is_sib = pL is None
        mu, sg = self.m_cand(12, ia, g, L if not left_is_sib else sb, R if left_is_sib else sb)
        zc = self.mid['W4'][:, [NB // 6, NB // 2, 5 * NB // 6]].reshape(-1).double()
        f = torch.sigmoid(mu[..., None].double() + sg[..., None].double() * zc[None, None])
        f = torch.where(g[..., None] > 0, f, torch.full_like(f, .5))
        g1, g2 = (2 * g[..., None] * f).float(), (2 * g[..., None] * (1 - f)).float()       # (B, NG2, Z)
        Z = g1.shape[-1]
        G1, G2 = g1.reshape(B, -1), g2.reshape(B, -1)
        nbL = L.repeat_interleave(Z, 1) if not left_is_sib else sb.repeat_interleave(Z, 1)
        nbR = sb.repeat_interleave(Z, 1) if not left_is_sib else R.repeat_interleave(Z, 1)
        e = self.exact_viol(4, 6, 2 * ia, G1, nbL, G2) + self.exact_viol(4, 6, 2 * ia + 1, G2, G1, nbR)
        vg = e.view(B, NG2, Z).min(-1).values                                                    # (B, NG2)
        u = ((v - lo) / (hi - lo).clamp_min(1e-6) * (NG2 - 1)).clamp(0, NG2 - 1)
        i0 = u.floor().long().clamp(max=NG2 - 2)
        return torch.maximum(vg.gather(1, i0), vg.gather(1, i0 + 1))

    def ptype(self, kp, i):
        m = kp // 3
        n3 = self.ts.c3.shape[1]
        idx = (i * m + torch.arange(m, device=self.dev)).clamp(max=n3 - 1)
        fr = self.ts.c3[:, idx].mean(1)
        return torch.where(fr == 0, 0, torch.where(fr == 1, 1, 2))

    def child_valid(self, s, ka, ia, v):
        """v (B, C) candidate child means of child ia (level ka) -> bool valid (B, C)."""
        m = ka // 3
        n3 = self.ts.c3.shape[1]
        idx = (ia * m + torch.arange(m, device=self.dev)).clamp(max=n3 - 1)
        c = self.ts.c3[:, idx].long()
        free = ~self.scal3[:, idx].all(1)
        if ka == 3:
            ok = (v < CALM) == (c[:, :1] == 1)
        else:
            code = (c * (2 ** torch.arange(m, device=self.dev))).sum(1)
            ok = self.F[ka][code[:, None], gidx(v)]
        return ok | free[:, None]

    def prune_v(self, L, valid):
        if self.tau <= 0 or L is None:
            return L
        m = L.masked_fill(~valid, NINF).max(1, keepdim=True).values
        return torch.where(L < m + math.log(self.tau), torch.full_like(L, NINF), L)

    def w_split4(self, s, i):
        ts = self.ts
        typ = f'W{s}'
        kp = SPL[s][1]
        (ka, ia), (kb, ib) = children(s, i)
        ii = torch.full((self.B,), i, device=self.dev)
        mu, ls, p, _, _ = m_t(self.M, ts, kp, self.bb, ii, self.sst)
        mu, sg = mu.double(), ls.double().exp()
        if self.hmode[typ]:
            lpc = self.hist[typ][0][None].expand(self.B, -1)
            lf_all = lambda: self.hist[typ][1][None].expand(self.B, -1, -1)
            lf_c = lambda c: self.hist[typ][1][c]
        else:
            bld = build9 if self.slow == 't' else build6
            toks = bld(ts, typ, self.bb, ii, self.M, self.sst, None, self.a6s)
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
        left = ts.hk[ka][:, ia - 1, 0] if ia > 0 else None
        rightP = ts.hk[kp][:, i + 1, 0] if i + 1 < n_of(kp, self.H) else None
        ag, bg, _ = kids(self.mid[typ].reshape(-1)[None].expand(self.B, -1))     # full grid (B, NB*NB)
        if s == 3 and os.environ.get('B9_EXACT') == '2':
            pp = 2 * pd[:, None]
            la = ts.hk[ka][:, ia - 1, 0].float() if ia > 0 else None
            rb = rightP.float() if rightP is not None else None
            sibf = lambda x: (pp.float() - x).clamp_min(0)
            va = self.exact2_viol(ia, ag.float(), la if la is not None else ag.float().mean(1), sibf, None)
            vb = self.exact2_viol(ib, bg.float(), None, sibf, rb if rb is not None else bg.float().mean(1))
            viol = (va + vb).double()
            free = ~self.scal3[:, min(ia * (ka // 3), self.ts.c3.shape[1] - 1)]
            viol = viol.masked_fill(free[:, None], 0.)
        elif s < 5 and os.environ.get('B9_EXACT'):
            na = n_of(ka, self.H)
            lA = ts.hk[ka][:, ia - 1, 0][:, None].expand_as(ag).float() if ia > 0 else ag.float()
            rB = (rightP[:, None].expand_as(bg).float() if rightP is not None else bg.float())
            viol = (self.exact_viol(s, ka, ia, ag.float(), lA, bg.float()) + self.exact_viol(s, kb, ib, bg.float(), ag.float(), rB)).double()
            free = ~self.scal3[:, min(ia * (ka // 3), self.ts.c3.shape[1] - 1)]
            viol = viol.masked_fill(free[:, None], 0.)
        else:
            viol = (self.child_viol(s, ka, ia, ag.float()) + self.child_viol(s, kb, ib, bg.float())).double()
        valid = viol <= 0
        nov = ~valid.any(1)
        self.mdead[s] += int(nov.sum())
        self.mdead_row[:, s - 3] += nov.float()
        inc_ = i * kp < 24 * (self.nd3 // 8)
        pt = self.ptype(kp, i)
        rec = torch.stack([(p - CALM).abs().double(), (p - CALM).double(), pt.double()], 1)
        if nov.any():
            self.dlog[s].append(rec[nov & inc_].cpu())
        if (i % 7) == 0:
            self.alog[s].append(rec[inc_].cpu())
        self.mexcl[s] += float((~valid).double().mean(1).sum())
        self.mexcl_n[s] += self.B
        if s == 5:
            lpj = (lpc[:, :, None] + lf_all()).reshape(self.B, -1)
            a, b = ag, bg
            logw = dev_ = None
            if weighted:
                sa = self.sc.s_t(a.float(), self.ctx3[:, ia:ia + 1]) * self.cal3[:, ia:ia + 1]
                sb = self.sc.s_t(b.float(), self.ctx3[:, ib:ib + 1]) * self.cal3[:, ib:ib + 1]
                blk = int(BLK6[i * 6 // 144])
                Tb = self.T[:, blk] if self.Teff is None else self.Teff
                need = Tb[:, None].long() - self.lex.long()[:, None] - sa - sb
                R = self.look.right(i)
                e = self.eps
                logw = self.prune_v(lgather(G6.window(R, e), need + e), valid)
                lo = torch.isfinite(R).float().argmax(1)
                hi = R.shape[1] - 1 - torch.isfinite(R).flip(1).float().argmax(1)
                dev_ = torch.maximum(lo[:, None] - (need + e), (need - e) - hi[:, None]).clamp_min(0).double()
            lw = self.low_logw(s, a, b, left, rightP, ka)
            if lw is not None:
                logw = lw if logw is None else logw + lw
            k = self.choose('W5', lpj, logw, viol, dev_)
            c, f = torch.div(k, NB, rounding_mode='floor'), k % NB
        else:
            vg = valid.view(self.B, NB, NB)
            vc = vg.any(-1)
            xg = viol.view(self.B, NB, NB)
            zmed = self.mid[typ][:, NB // 2][None].expand(self.B, -1)
            a, b, _ = kids(zmed)
            logw = None
            if weighted:
                logw = self.prune_v(self.look.cand(i, ka, ia, torch.stack([a, b], -1), left.double() if left is not None else None,
                                                   rightP.double() if rightP is not None else None), vc)
            lw = self.low_logw(s, a, b, left, rightP, ka)
            if lw is not None:
                logw = lw if logw is None else logw + lw
            c = self.choose(typ, lpc, logw, xg.min(-1).values)
            lf = lf_c(c)
            vf = vg[self.bb, c]
            lf = torch.where(vf.any(1, keepdim=True), lf.masked_fill(~vf, NINF), lf)
            f = torch.multinomial(torch.softmax(lf, -1), 1, generator=self.gen).squeeze(1)
            f = torch.where(vf.any(1), f, xg[self.bb, c].argmin(1))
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

    def merge_state(self, sub, rows):
        r = rows.cpu().numpy()
        n = min(self.ts.c3.shape[1], sub.ts.c3.shape[1])
        c3 = self.ts.c3.clone()
        c3[rows, :n] = sub.ts.c3[:, :n]
        set_c3(self.ts, c3)
        self.M_b[r] = sub.M_b
        self.mdead_row[rows] = sub.mdead_row
        for s_ in (3, 4, 5):
            self.mdead[s_] += sub.mdead[s_]
            self.mexcl[s_] += sub.mexcl[s_]
            self.mexcl_n[s_] += sub.mexcl_n[s_]
        for k in self.sstats:
            self.sstats[k] += sub.sstats[k]
        for s_ in (3, 4, 5):
            self.dlog[s_] += sub.dlog[s_]
            self.alog[s_] += sub.alog[s_]
        self.top_excl[0] += sub.top_excl[0]
        self.top_excl[1] += sub.top_excl[1]
        self.top_allx += sub.top_allx
        self.sess += sub.sess

    def dead_analysis(self):
        bins = (0, .1, .25, .5, 1, 2, 1e9)
        out = {}
        for s_ in (3, 4, 5):
            for nm, L in (('dead', self.dlog[s_]), ('all', self.alog[s_])):
                if not L:
                    out[f'{nm}_{s_}'] = None
                    continue
                X = torch.cat(L).numpy()
                h = np.histogram(X[:, 0], bins)[0]
                out[f'{nm}_{s_}'] = dict(n=int(len(X)), dist_hist={f'{bins[k]}-{bins[k + 1]}': float(h[k] / len(X)) for k in range(len(h))},
                                         dist_q=[float(np.quantile(X[:, 0], q)) for q in (.1, .5, .9)],
                                         above_frac=float((X[:, 1] >= 0).mean()),
                                         type_share=dict(all_high=float((X[:, 2] == 0).mean()), all_low=float((X[:, 2] == 1).mean()),
                                                         mixed=float((X[:, 2] == 2).mean())))
        return out

    def viol_share(self):
        """share of calendar 3 h segments whose final value contradicts the state, per synthetic year."""
        n3 = self.ts.c3.shape[1]
        bad = ((self.ts.hk[3][:, :n3, 0] < CALM).float() != self.ts.c3) & self.scal3
        return (bad.float().sum(1) / self.scal3.float().sum(1)).cpu().numpy()

    def sreport(self):
        dy = self.mdead_row.sum(1).cpu().numpy()
        vs = self.viol_share()
        return dict(dead_per_year=dict(frac_zero=float((dy == 0).mean()), mean=float(dy.mean()), p50=float(np.median(dy)),
                                       p90=float(np.percentile(dy, 90)), max=float(dy.max()),
                                       hist={str(int(k)): int((dy == k).sum()) for k in np.unique(dy)},
                                       by_level_mean=self.mdead_row.mean(0).cpu().numpy().tolist()),
                    viol_state_share=dict(mean=float(vs.mean()), max=float(vs.max())),
                    dead_analysis=self.dead_analysis(), mask_dead=dict(self.mdead), mask_excl_frac={s: self.mexcl[s] / max(self.mexcl_n[s], 1) for s in (3, 4, 5)},
                    top_excl_frac=self.top_excl[0] / max(self.top_excl[1], 1), top_all_excluded=self.top_allx, state=dict(self.sstats),
                    sf_top_ess=(dict(p50=float(np.median(self.sess)), p10=float(np.percentile(self.sess, 10)), mean=float(np.mean(self.sess)))
                                if self.sess else None))


STATE_EXTRA = ()                                         # extra mixins placed before StateMix (b10_tst sets (TSTop,))


def make_state(base):
    class GenS(*STATE_EXTRA, StateMix, base):
        pass

    GenS.__name__ = f'S_{base.__name__}'
    return GenS


def make_retry_state(base, post):
    R = make_retry(make_state(base), post)

    class GenRS(R):
        def merge(self, sub, rows):
            super().merge(sub, rows)
            self.merge_state(sub, rows)

    GenRS.__name__ = f'RS_{base.__name__}'
    return GenRS


# ------------------------------------------------------------------ setup helpers
class _U(pickle.Unpickler):
    def find_class(self, mod, name):
        if mod == '__main__':
            mod = 'b1.b9_state'
        return super().find_class(mod, name)


def load_models():
    m3 = _U(open(f'{OUT}/b9_state3.pkl', 'rb')).load()
    m4 = _U(open(f'{OUT}/b9_state4.pkl', 'rb')).load()
    return {**m3, **m4}


def low_nets():
    from b1.b6core import AR6
    out = {}
    for g in ('W3', 'W4', 'W5'):
        n = AR6().to(dev).eval()
        n.load_state_dict(torch.load(f'{OUT}/b9low/b6_low_{g}_best.pt', map_location=dev)['net'])
        out[g] = n
    return out


def state_post(col, models, feas, qn_top, qn_low, tau, eps, calm=True, lnets=None):
    """post(G): look / tau / eps (P3, calm on) + the state configuration of the column."""
    from b1.b6p import setup
    cfg = COLS[col]

    def post(G):
        if lnets is not None:
            G.nets = dict(G.nets)
            G.nets.update(lnets)
        if calm:
            G.look = LookState(G, qn_top if qn_top is not None else qn_low, eps, True)
            G.tau, G.eps = tau, eps
            if cfg['mode'] in ('SF', 'TS', 'TS2'):
                G.wl = tuple(w for w in G.wl if w != 'top')
        seed = getattr(G, '_seed0', 0) if not hasattr(G, '_sseed') else G._sseed
        G.set_state(cfg['mode'], models, feas, cfg['low'], qn_low if calm else None, seed)
        if cfg['mode'] in ('TS', 'TS2'):
            G.set_ts(seed, pv2=cfg['mode'] == 'TS2')
        if cfg['mode'] in ('VS2', 'TS2'):
            G.set_v2()
    return post


def grun(col, part, npart=4, ny=200, seed0=6000):
    """train calendar years, column setting without calm (G-tilt + states + mask) -> samples for the column's q."""
    from b1.b6core import load_m
    from b1.b6p import train_T2
    t0 = time.time()
    D, sst = G6.load_all()
    M = load_m(dev)
    T2 = train_T2(D)
    yrs = D['yr_tr']
    idx_all = [k % len(yrs) for k in range(ny)]
    per = ny // npart
    idx = idx_all[part * per:(part + 1) * per]
    top, (nets, _) = G6.load_top(), G6.load_low()
    sel, hist = G6.load_sel_hist()
    wt, wl = G6.weights_of('tilt')
    models, feas = load_models(), load_feas()
    lnets = low_nets() if COLS[col]['low'] == 't' else None
    post = state_post(col, models, feas, None, None, 0., 0, calm=False, lnets=lnets)
    cls = make_retry_state(G6.Gen6, post)
    out = {f'V{K}': [] for K in (144, 24, 12, 6, 3)}
    extra = dict(dead0=[], tries=[], c3=[], M_b=[])
    srep = []
    for a in range(0, len(idx), 25):
        ii = idx[a:a + 25]
        seqs = [yrs[k] for k in ii]
        T = torch.tensor(T2[ii], dtype=torch.float32)
        G = cls(top, nets, sel, hist, D['bins6'], D['a6'], D['st'], seqs, 1, dev, seed0 + 1000 * part + a, D['sc_formal'], T, None, M, sst,
                wl=(), wtop=wt, wlow=wl)
        G._post(G)
        G.skeleton()
        for K in (144, 24, 12, 6, 3):
            out[f'V{K}'].append(G.ts.hk[K][..., 0].cpu().numpy())
        extra['dead0'].append(G.dead0.cpu().numpy()), extra['tries'].append(G.tries.cpu().numpy())
        extra['c3'].append(G.ts.c3.cpu().numpy().astype(np.int8)), extra['M_b'].append(G.M_b)
        srep.append(G.sreport())
        print('grun', col, part, a + len(ii), '/', len(idx), f'{time.time() - t0:.0f}s', 'dead0', int(G.dead0.sum()), 'tries', int(G.tries.sum()),
              'left', G.retry_left, G.sreport(), flush=True)
    Z = {k: np.concatenate(v) for k, v in out.items()}
    Z.update({k: np.concatenate(v) for k, v in extra.items()})
    Z.update(year_idx=np.array(idx), T2=T2[idx])
    np.savez(f'{OUT}/b9_grun_{col}_{part}.npz', **Z)
    import json
    json.dump(srep, open(f'{OUT}/b9_grun_{col}_{part}.json', 'w'), indent=1, default=float)
    print('done', f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'grun':
        grun(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 4, int(sys.argv[5]) if len(sys.argv) > 5 else 200)
    elif sys.argv[1] == 'feas':
        F = load_feas()
        print(F['share'], {K: v.mean(1).round(3).tolist()[:8] for K, v in F['F'].items() if K < 24})
