"""B10 follow-up (user decision 2026-12-13): columns without W_day, lower levels = B9 '-t' nets + two-level feasibility mask
(B9_EXACT=2), no whole-year re-generation (B9_MAXTRY=0).

TS-t       top = B10 section 5b (G-tilt x P_V(n_s | candidate) with the daily condition F(m_d), v_min = 0; budget n_s from M_b (S)
           and p_S; arrangement by the p_V DP inside each 6-d segment, carry within the block), no calm lookahead on the top
           level; below: B9 VS-t machinery (mask, -t nets, the column's own calm q refit on its no-calm samples).
oracle-S-t real daily means + real M_b, states drawn by the B9 block DP with p_V (as VS-t, M_b real), -t nets + mask, no calm.

python -m b1.b10_tst grun PART [NPART]     TS-t no-calm training-year samples -> b9_grun_TS-t_{PART}.npz (then b1.b9_q TS-t)
python -m b1.b10_tst eval SEED             TS-t evaluation (b9_eval) -> b9_eval_TS-t_s{SEED}.json / .npz
python -m b1.b10_tst oracleS               oracle-S-t -> b9_oracle_St.json, b9_oracle/St.npz
"""
import sys

import numpy as np
import torch

import b1.b9_gen as B9
from b1.b10_gen import B10Mix, feas_k_t
from b1.b10_pv2 import NC, day_feats, draw_stretch2, load_pv2, year_states
from b1.b10core import site10
from b1.b4_gen import BLK6
from b1.b4core import NBLK, SU
from b1.b9_state import B3, block_dp, block_feats, x_of
from b1.core import CALM


class TSTop(B10Mix):
    """B10 5b top on a B9 StateMix generator. Inactive unless set_ts() was called (bmode == 'TS')."""

    def skeleton(self, *a, **k):
        return super(B10Mix, self).skeleton(*a, **k)            # skip B10Mix.skeleton (W_day lower), keep StateMix / Gen

    def in_cal(self, K, idx):
        # B10Mix keeps self.nd as a numpy array; b4's in_cal compares against a tensor
        sh = idx.shape
        nd = self.nd if torch.is_tensor(self.nd) else torch.as_tensor(np.asarray(self.nd))
        nd = nd.to(idx.device)
        return (idx.reshape(self.B, -1) * K < 24 * nd[:, None]).reshape(sh)

    def set_ts(self, seed, pv2=False):
        self.bmode = 'TS'
        self.pv2 = pv2
        self.DM = site10()['DM']
        self.brng = np.random.default_rng(int(seed) + 101)
        self.bstats = dict(ts_forced=0, ts_forced_absdiff=0, ts_block_leftover=0, ts_block_leftover_abs=0)
        self.ts_ess = []
        n3 = self.ts.hk[3].shape[1]
        self.c3 = torch.zeros(self.B, n3, dtype=torch.long, device=self.dev)
        self.nd = np.array([q['ndays'] for q in self.rep])
        for a in ('n_s', '_S'):
            if hasattr(self, a):
                delattr(self, a)

    def set_run(self):
        super().set_run()
        if self.smode == 'VS2':
            self.states_v2()
        if getattr(self, 'bmode', None) == 'TS':
            self._put_states([self.c3[k, :self.nd[k] * 8].cpu().numpy() for k in range(self.B)])
            self._day_check()

    # ---------------- p_V2 (count model + arrangement)
    def set_v2(self):
        self.cm2 = load_pv2()
        self.bst2 = dict(M_infeasible=0, M_infeasible_absdiff=0)
        cm = self.cm2
        assert cm.kind == 'mlp'
        import copy
        self._cnet = copy.deepcopy(cm.net).to(self.dev).float().eval()
        self._cmu = torch.tensor(cm.mu, dtype=torch.float32, device=self.dev)
        self._csd = torch.tensor(cm.sd, dtype=torch.float32, device=self.dev)
        nd_max = max(q['ndays'] for q in self.rep)
        ang = np.zeros((self.B, nd_max + 6))
        for k, q in enumerate(self.rep):
            nd = q['ndays']
            ang[k, :nd] = q['doya'][np.minimum(np.arange(nd) * 24 + 12, len(q['doya']) - 1)]
        self._cang = torch.tensor(ang, dtype=torch.float32, device=self.dev)
        n6 = max(len(q['h'][144]['V']) for q in self.rep)
        m6 = np.zeros((self.B, n6))
        s6 = np.zeros((self.B, n6))
        for k, q in enumerate(self.rep):
            m6[k, :len(q['h'][144]['V'])] = q['h'][144]['V']
            s6[k, :len(q['h'][144]['V'])] = q['given'][:, 0]
        self._cm6 = torch.tensor(m6, dtype=torch.float32, device=self.dev)
        self._cs6 = torch.tensor(s6, dtype=torch.float32, device=self.dev)

    def states_v2(self, real_M=False):
        pm = self.smodels[('V', B9.USE_D)]
        mm = self.smodels[('M', 'V')]
        T = self.T.cpu().numpy() / SU
        C = []
        for k, q in enumerate(self.rep):
            nd = q['ndays']
            dm = self.ts.hk[24][k, :nd, 0].cpu().numpy().astype(float)
            L = np.array([min(B3[b + 1], nd * 8) - B3[b] for b in range(NBLK)], float)
            if real_M:
                cr = (q['h'][3]['V'][:nd * 8] < CALM).astype(int)
                M = np.array([cr[B3[b]:min(B3[b + 1], nd * 8)].sum() for b in range(NBLK)])
            else:
                mu = mm.pred(block_feats(q, T[k], 'V', dm), L)
                raw = np.rint(mu + self.srng.choice(mm.res, size=len(mu)))
                M = np.clip(raw, 0, L).astype(int)
                self.sstats['M_clip'] += int((M != raw).sum())
            c, Mu = year_states(self.cm2, pm, q, dm, M, self.srng, stats=self.bst2)
            self.M_b[k] = Mu
            C.append(c)
        self._put_states(C)
        self._day_check()

    @torch.no_grad()
    def _count_lp_t(self, j, days):
        """log P(n_L | c_prev) for the 6 days of segment j under each candidate: (B, C, 6, 2, 9)."""
        B, C = days.shape[:2]
        ld = torch.log(days.float().clamp_min(.1) / CALM)
        prev = torch.log(self.ts.hk[24][:, 6 * j - 1, 0].float().clamp_min(.1) / CALM)[:, None, None].expand(-1, C, 1) if j > 0 else ld[..., :1]
        lp = torch.cat([prev, ld[..., :-1]], -1)
        ln = torch.cat([ld[..., 1:], ld[..., -1:]], -1)
        ang = self._cang[:, 6 * j:6 * j + 6][:, None].expand(-1, C, -1)
        m6 = self._cm6[:, j][:, None, None].expand(-1, C, 6)
        s6 = self._cs6[:, j][:, None, None].expand(-1, C, 6)
        out = []
        for cp in (0., 1.):
            X = torch.stack([ld, lp, ln, torch.full_like(ld, cp), torch.sin(ang), torch.cos(ang), m6, s6], -1)
            z = self._cnet((X - self._cmu) / self._csd)
            z = z.masked_fill(~feas_k_t(days.float(), self.DM), -1e9)
            out.append(torch.log_softmax(z, -1))
        return torch.stack(out, -2)

    @torch.no_grad()
    def _seg_counts_v2(self, p1, lpc, c0, nlen):
        """exact log P(segment count = n) under p_V2: p1 (B, C, 48, 2), lpc (B, C, 6, 2, 9). -> (B, C, 49)."""
        B, C = p1.shape[:2]
        dv = self.dev
        p1 = p1.double()
        s = torch.zeros(B, C, 49, 2, dtype=torch.float64, device=dv)
        s[torch.arange(B), :, 0, torch.as_tensor(c0, device=dv)] = 1.
        lsc = torch.zeros(B, C, dtype=torch.float64, device=dv)
        for d in range(6):
            a = torch.zeros(B, C, 2, NC, 2, dtype=torch.float64, device=dv)       # [c0, n, c]
            a[:, :, 0, 0, 0] = 1.
            a[:, :, 1, 0, 1] = 1.
            for t in range(8):
                pc = p1[:, :, 8 * d + t]                                            # (B, C, 2) by current c
                low = (a * pc[:, :, None, None, :]).sum(-1)
                high = (a * (1 - pc)[:, :, None, None, :]).sum(-1)
                na = torch.zeros_like(a)
                na[..., 1:, 1] = low[..., :-1]
                na[..., 0] = high
                a = na
            sm = a.sum(-1, keepdim=True)
            cond = torch.where(sm > 0, a / sm.clamp_min(1e-300), torch.zeros_like(a))
            T = torch.exp(lpc[:, :, d].double())[..., None] * cond                 # (B, C, 2, 9, 2)
            ns = torch.zeros_like(s)
            for n in range(NC):
                ns[:, :, n:] += torch.einsum('bcuk,bckl->bcul', s[:, :, :49 - n], T[:, :, :, n, :])
            tot = ns.sum((2, 3)).clamp_min(1e-300)
            ns = ns / tot[..., None, None]
            act = (8 * d < nlen)[:, None]
            lsc = lsc + torch.where(act, torch.log(tot), torch.zeros_like(tot))
            s = torch.where(act[..., None, None], ns, s)
        return torch.log(s.sum(-1).clamp_min(0)) + lsc[..., None]

    def top_logw(self, j, days):
        if getattr(self, 'pv2', False):
            self._cj_days = (j, days)
        return super().top_logw(j, days)

    def _fwd_counts(self, p1, okd, c0, nlen):
        if not getattr(self, 'pv2', False):
            return super()._fwd_counts(p1, okd, c0, nlen)
        j, days = self._cj_days
        return self._seg_counts_v2(p1, self._count_lp_t(j, days), c0, nlen)

    def top_unit4(self, j):
        if not (getattr(self, 'bmode', None) == 'TS' and getattr(self, 'pv2', False)):
            return super().top_unit4(j)
        super(B10Mix, self).top_unit4(j)
        days = self.ts.hk[24][:, 6 * j:6 * j + 6, 0]
        P1 = self._pv_cands(j, days[:, None]).double()[:, 0].cpu().numpy()        # (B, 48, 2)
        LPC = self._count_lp_t(j, days[:, None])[:, 0].double().cpu().numpy()     # (B, 6, 2, 9)
        for k, q in enumerate(self.rep):
            nd = q['ndays']
            a, e = 48 * j, min(48 * j + 48, nd * 8)
            if e <= a:
                continue
            ndj = (e - a) // 8
            tgt = int(self._ts_tgt[k])
            s, Mu, _ = draw_stretch2(P1[k, :ndj * 8].reshape(ndj, 8, 2), LPC[k, :ndj], int(self.ts_prev_c[k]), tgt, self.brng)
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

    def sreport(self):
        r = super().sreport()
        if getattr(self, 'bmode', None) == 'TS':
            e = np.array(self.ts_ess) if self.ts_ess else np.array([np.nan])
            r['ts'] = dict(self.bstats, ess=dict(p50=float(np.nanmedian(e)), p10=float(np.nanpercentile(e, 10)), mean=float(np.nanmean(e))))
        if hasattr(self, 'bst2'):
            r['pv2'] = dict(self.bst2)
        return r


B9.STATE_EXTRA = (TSTop,)
B9.COLS['TS-t'] = dict(mode='TS', low='t')
B9.COLS['VS-t2'] = dict(mode='VS2', low='t')
B9.COLS['TS-t2'] = dict(mode='TS2', low='t')


def oracle_states(G):
    """real M_b per block, states by the B9 block DP with p_V (no d) and the real daily means."""
    pm = G.smodels[('V', B9.USE_D)]
    C = []
    for k, q in enumerate(G.rep):
        nd = q['ndays']
        dm = G.ts.hk[24][k, :nd, 0].cpu().numpy().astype(float)
        X, pos, doy = x_of(q, 'V', dm)
        P = pm.table(X, pos, doy)
        cr = (q['h'][3]['V'][:nd * 8] < CALM).astype(int)
        n = len(X)
        c = np.zeros(n, int)
        st = (0, 1)
        for b in range(NBLK):
            a, e = B3[b], min(B3[b + 1], n)
            if e <= a:
                continue
            s, fin = block_dp(P[a:e], int(cr[a:e].sum()), st[0], st[1], G.srng, 1)
            c[a:e] = s[0]
            st = fin[0]
            G.M_b[k, b] = int(cr[a:e].sum())
        C.append(c)
    G._put_states(C)
    G._day_check()


def main():
    cmd = sys.argv[1]
    if cmd == 'grun':                       # grun PART [NPART] [COL]
        B9.grun(sys.argv[4] if len(sys.argv) > 4 else 'TS-t', int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    elif cmd == 'eval':                     # eval SEED [COL]
        import b1.b9_eval as E9
        sys.argv = [sys.argv[0], sys.argv[3] if len(sys.argv) > 3 else 'TS-t', sys.argv[2]]
        E9.main()
    elif cmd in ('oracleS', 'oracleS2'):
        import b1.b9_oracle as O
        orig = B9.StateMix.real_states

        v2 = cmd == 'oracleS2'

        def rs(self):
            if v2:
                self.set_v2()
                self.states_v2(real_M=True)
            else:
                oracle_states(self)
        B9.StateMix.real_states = rs
        O.make_state = B9.make_state
        sys.argv = [sys.argv[0], 't']
        import os
        out = O.OUT
        import shutil
        shutil.copy2(f'{out}/b9_oracle/t.npz', f'{out}/b9_oracle/t_keep.npz')
        shutil.copy2(f'{out}/b9_oracle_t.json', f'{out}/b9_oracle_t_keep.json')
        O.main()
        B9.StateMix.real_states = orig
        nm = 'St2' if v2 else 'St'
        os.replace(f'{out}/b9_oracle/t.npz', f'{out}/b9_oracle/{nm}.npz')
        os.replace(f'{out}/b9_oracle_t.json', f'{out}/b9_oracle_{nm}.json')
        shutil.copy2(f'{out}/b9_oracle/t_keep.npz', f'{out}/b9_oracle/t.npz')
        shutil.copy2(f'{out}/b9_oracle_t_keep.json', f'{out}/b9_oracle_t.json')


if __name__ == '__main__':
    main()
