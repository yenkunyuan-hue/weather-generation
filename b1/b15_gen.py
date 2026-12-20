"""B15 generation.

Columns (training / sampling seed = suffix _sN; lower modules W3-W5, solar K, A6, DF3 = the B13 K checkpoints of that seed)
  K, K-g                  B13's columns, unchanged code path
  K+nb, K+nb-c            P3 TopNet (G-tilt; -c: + its calm lookahead with the real month calm C_b as target), K+nb states
  J-{K,A}[-c][+G]         TopJ from the real (m6, s6, k6, sK6)
  M-{K,A}[-c][+G]         TopM from the month quantities -> TopJ
  +G: TopJ with the top G-tilt over 256 candidates (refit on its own training-year samples). No calm lookahead on TopJ (C_b is its input).
  K+nb-nk                 K+nb with the 24-d knob switched off below the daily mean (O1 check only)
Knob: J and M columns never see the source year's 24-d knob: TopJ has no such input, W3-W5 / solar K / A6 get their trained
  "knob missing" flag, DF3's knob channels are computed from the generated 3 h skeleton itself.
Leak guard: J / M generators get sequence dicts in which every real wind / solar value below 6 d is removed (NaN), and for M also
  the 6-d values are replaced by TopM's.
-c: target C_b -> M_b model (no knob) -> states by the block DP -> calm lookahead on W3 / W4 / W5 with the column's own q (refit on
  200 training-year samples without calm), tau and eps as in K-g.

python -m b1.b15_gen run DEPTH COL SEED GROUP[,GROUP]   DEPTH FULL | O1; GROUP hold | eval | train (8 samples) | yYYYY (200 samples)
python -m b1.b15_gen g0q COL SEED                       200 training years without calm -> calm q of COL-c
python -m b1.b15_gen gtilt BASE SEED                    TopJ top G-tilt
python -m b1.b15_gen exact                              fast vs original feasibility search (section 6)
"""
import os

os.environ.setdefault('B9_MAXTRY', '0')
os.environ.setdefault('B9_EXACT', '2')

import json            # noqa: E402
import math            # noqa: E402
import pickle          # noqa: E402
import sys             # noqa: E402
import time            # noqa: E402
from types import SimpleNamespace   # noqa: E402

import numpy as np     # noqa: E402
import torch           # noqa: E402

import b1.b13_gen as G13                          # noqa: E402
import b1.b10_tst as TST                          # noqa: E402
import b1.b6_gen as G6                            # noqa: E402
import b1.b9_gen as B9                            # noqa: E402
import b1.b15_state as ST                         # noqa: E402
from b1.b15core import (BSEG, JT, MI, MTYPES, N6, NBLK, ODIR, block_q, build_J, build_M, g6, load_net, mdecode, midpoints, mpartial,   # noqa: E402
                        mtypes, shape_decode, slim, solve_log)
from b1.b4core import SU                          # noqa: E402
from b1.b6core import phi_top, phi_top_np         # noqa: E402
from b1.core import CALM                          # noqa: E402
from b1.prep import OUT                           # noqa: E402

dev = G6.dev
SMOKE = bool(os.environ.get('B15_SMOKE'))
BASE = f'{ODIR}/smk' if SMOKE else ODIR
GDIR, MDIR = f'{BASE}/gen', f'{BASE}/m'
NSAMP, NBIG, CHUNK, NC256 = 8, 200, int(os.environ.get('B15_CHUNK', 100)), 256


# ------------------------------------------------------------------ patches
def _nk(ts, b, drop):
    if drop is None and getattr(ts, 'noknob', False):
        drop = torch.zeros(len(b), 3, device=ts.dev)
        drop[:, 0] = 1.
    return drop


_b9, _b6 = B9.build9, G6.build6
B9.build9 = lambda ts, typ, b, i, m, st, drop=None, a6=(0., 1.): _b9(ts, typ, b, i, m, st, _nk(ts, b, drop), a6)
G6.build6 = lambda ts, typ, b, i, m, st, drop=None, a6=(0., 1.): _b6(ts, typ, b, i, m, st, _nk(ts, b, drop), a6)

_exact_slow = B9.StateMix.exact_viol


def _feas(self, ia, v, mu, sg):
    """violation of the 6 h -> 3 h split without the 1024-bin search: a convex function of the share f for (low, low) / (high, high)
    (minimum at f = 1/2: only the two bins around it matter), non-decreasing in f for (low, high), non-increasing for (high, low)
    (the first / last bin). Zero exactly where the original is zero; positive values can differ by float32 rounding."""
    mu, sg, vv = mu.double(), sg.double(), v.double()
    if not hasattr(self, '_zs'):
        self._zs = self.mid['W5'].reshape(-1).double().sort().values
    z = self._zs
    n3 = self.ts.c3.shape[1]
    a, b = min(2 * ia, n3 - 1), min(2 * ia + 1, n3 - 1)
    ca, cb = self.ts.c3[:, a] == 1, self.ts.c3[:, b] == 1
    k = torch.searchsorted(z, (-mu / sg).contiguous()).clamp(1, len(z) - 1)
    same = (ca == cb)[:, None]
    i0 = torch.where(same, k - 1, torch.where(ca[:, None], torch.zeros_like(k), torch.full_like(k, len(z) - 1)))
    i1 = torch.where(same, k, i0)
    out = None
    for i in (i0, i1):
        f = torch.sigmoid(mu + sg * z[i])
        f = torch.where(vv > 0, f, torch.full_like(f, .5))
        e = self.child_viol(5, 3, 2 * ia, (2 * vv * f).float()) + self.child_viol(5, 3, 2 * ia + 1, (2 * vv * (1 - f)).float())
        out = e if out is None else torch.minimum(out, e)
    return out


class _Rows:
    """a few rows of a StateMix: what the original search reads, with M's mu, sigma already known."""
    child_viol = B9.StateMix.child_viol

    def __init__(self, G, rows, ms):
        self.ts, self.scal3, self.mid, self.dev, self.Dt = SimpleNamespace(c3=G.ts.c3[rows]), G.scal3[rows], G.mid, G.dev, G.Dt
        self.m_cand = lambda *a: ms


def _orig(G, call, rows):
    s, ka, ia, v, mu, sg = call
    return _exact_slow(_Rows(G, rows, (mu[rows], sg[rows])), s, ka, ia, v[rows], None, None)


def _pair(self, key, val, redo):
    """w_split4 adds the violations of the two children; positive values are used only in rows without any valid candidate (dead ends:
    the least violating one is taken). For those rows both children get the original search, in place, before the sum is formed."""
    p = getattr(self, '_prev', None)
    if p is None or p[0] != key or p[1].shape != val.shape:
        self._prev = (key, val, redo)
        return val
    self._prev = None
    rows = torch.nonzero(~((p[1] + val) <= 0).any(1)).squeeze(1)
    for c in range(0, len(rows), 16):
        r = rows[c:c + 16]
        p[1][r], val[r] = p[2](r), redo(r)
    return val


def exact_fast(self, s, ka, ia, v, pL, pR):
    if s != 4:
        return _exact_slow(self, s, ka, ia, v, pL, pR)
    mu, sg = self.m_cand(ka, ia, v, pL, pR)
    out, call = _feas(self, ia, v, mu, sg), (s, ka, ia, v, mu, sg)
    if getattr(self, '_in2', None) is not None:
        self._in2.append(call)
        return out
    return _pair(self, ('e1', ia // 2), out, lambda r: _orig(self, call, r))


_exact2 = B9.StateMix.exact2_viol


def exact2_fast(self, ia, v, pL, sib, pR, NG2=64):
    self._in2 = []
    out = _exact2(self, ia, v, pL, sib, pR, NG2)
    C, self._in2 = self._in2, None
    lo, hi = v.min(1, keepdim=True).values, v.max(1, keepdim=True).values

    def redo(r):
        e = _orig(self, C[0], r) + _orig(self, C[1], r)
        vg = e.view(len(r), NG2, -1).min(-1).values
        u = ((v[r] - lo[r]) / (hi[r] - lo[r]).clamp_min(1e-6) * (NG2 - 1)).clamp(0, NG2 - 1)
        i0 = u.floor().long().clamp(max=NG2 - 2)
        return torch.maximum(vg.gather(1, i0), vg.gather(1, i0 + 1))
    return _pair(self, ('e2', ia // 2), out, redo)


def set_fast(on):
    B9.StateMix.exact_viol, B9.StateMix.exact2_viol = (exact_fast, exact2_fast) if on else (_exact_slow, _exact2)


set_fast(True)
_states13 = TST.TSTop.states_v2


def states_v2(self, real_M=False):
    nb = getattr(self, 'nb', None)
    if nb is None:
        return _states13(self, real_M)
    C = []
    self.logP_b = np.full((self.B, NBLK), np.nan)
    for k, q in enumerate(self.rep):
        nd = q['ndays']
        dm = self.ts.hk[24][k, :nd, 0].cpu().numpy().astype(float)
        P1, LPC = nb.tables(q, dm)
        if self.Cb is None:
            c = ST.states_free(P1, LPC, self.srng)
            self.M_b[k] = [c[ST.B3[b]:min(ST.B3[b + 1], nd * 8)].sum() for b in range(NBLK)]
        else:
            L = ST.L_of(q)
            mu = self.mbm.pred(ST.mb_feats(q, self.Cb[k], dm), L)
            raw = np.rint(mu + self.srng.choice(self.mbm.res, size=NBLK))
            M = np.clip(raw, 0, L).astype(int)
            self.sstats['M_clip'] += int((M != raw).sum())
            c, self.M_b[k], self.logP_b[k] = ST.states_block(P1, LPC, M, self.srng)
            self.bst2['M_infeasible'] += int((self.M_b[k] != M).sum())
            self.bst2['M_infeasible_absdiff'] += int(np.abs(self.M_b[k] - M).sum())
        C.append(c)
    self._put_states(C)
    self._day_check()


TST.TSTop.states_v2 = states_v2


# ------------------------------------------------------------------ columns
def cfg(col):
    gt = col.endswith('+G')
    c = col[:-2] if gt else col
    calm = c.endswith('-c') or c == 'K-g'
    c0 = c[:-2] if c.endswith('-c') else c
    if c0 in ('K', 'K-g'):
        return dict(kind='K13', calm=calm)
    if c0 in ('K+nb', 'K+nb-nk'):
        return dict(kind='P3', calm=calm, nk=c0.endswith('-nk'), base0='K+nb')
    s, base = c0.split('-')
    return dict(kind=s, base=base, calm=calm, gt=gt, nk=True, base0=c0)


_D, _MID = {}, {}


def all_years():
    D = G13.data()['D']
    if not _D:
        for Y, q in zip(D['yr_tr_years'], D['yr_tr']):
            _D[Y] = q
        _D.update({2019: D['yr_ho'][0], 2020: D['yr_ho'][1]})
        for Y in range(2021, 2026):
            _D[Y] = D['ev'][Y]
    return _D


def group_years(g):
    if g.startswith('y'):
        return [int(g[1:])], NBIG
    return {'hold': [2019, 2020], 'eval': list(range(2021, 2026)), 'train': list(range(2005, 2019))}[g], NSAMP


def t2_year(Y):
    """K-g's T2 month targets (B13)."""
    g = 'hold' if Y in (2019, 2020) else 'eval' if Y > 2020 else 'train'
    ys = group_years(g)[0]
    return G13.t2_of(g, ys)[ys.index(Y)]


# ------------------------------------------------------------------ TopM / TopJ samplers
def bins_mid():
    if not _MID:
        b = pickle.load(open(f'{ODIR}/bins.pkl', 'rb'))
        _MID.update({m: {k: midpoints(v, dev) for k, v in b[m].items()} for m in ('M', 'J')})
    return _MID


def draw(net, hq, gen, two=False):
    lc = net.head_c(hq)
    if two:
        lc = lc.masked_fill(torch.arange(lc.shape[-1], device=dev)[None] >= 2, -1e9)
    c = torch.multinomial(torch.softmax(lc, -1), 1, generator=gen).squeeze(1)
    if two:
        return c, None
    return c, torch.multinomial(torch.softmax(net.fine(hq, c), -1), 1, generator=gen).squeeze(1)


def month_given(S):
    """list of slim source years (one per row) -> (B, 12, 7) features, weights; everything TopM reads."""
    from b1.b15_train import win_g
    F, W = [], []
    for s in {id(s): s for s in S}.values():
        Bs = [block_q(s, np.array([BSEG[i]]), int(BSEG[i + 1] - BSEG[i])) for i in range(NBLK)]
        f = np.stack([[B['mu'][0], B['sig'][0], B['C'][0], B['K'][0], B['sigK'][0], np.sin(B['doy'][0]), np.cos(B['doy'][0])] for B in Bs])
        s['_mg'] = (f, [B['w'][0] for B in Bs], win_g(f[None, :, 0])[0], win_g(f[None, :, 3])[0])
    f = np.stack([s['_mg'][0] for s in S])
    w = [np.stack([s['_mg'][1][i] for s in S]) for i in range(NBLK)]
    t = lambda a: torch.tensor(a, dtype=torch.float64, device=dev)
    return t(f), [t(x) for x in w], t(np.stack([s['_mg'][2] for s in S])), t(np.stack([s['_mg'][3] for s in S]))


@torch.no_grad()
def sample_M(net, S, calm, gen):
    """-> m6, s6, k6, sk6 (B, 61) float64, stats."""
    mid = bins_mid()['M']
    f, w, g, gK = month_given(S)
    B = len(S)
    ff, keep = f.float(), torch.full((B,), float(calm), device=dev)
    if not calm:
        ff[..., 2] = 0.
    out = torch.zeros(B, N6, 4, dtype=torch.float64, device=dev)
    nfail = 0
    for i in range(NBLK):
        n, a = int(BSEG[i + 1] - BSEG[i]), int(BSEG[i])
        mu, sig, K, sK = f[:, i, 0], f[:, i, 1], f[:, i, 3], f[:, i, 4]
        X, known = torch.zeros(B, len(MTYPES), dtype=torch.float64, device=dev), torch.zeros(B, len(MTYPES), dtype=torch.bool, device=dev)
        dec = lambda: mdecode(X, n, mu, sig, K, sK, w[i], g[:, i], gK[:, i])
        vals = dec()
        ii = torch.full((B,), i, device=dev)
        prev = out[:, a - 2:a].float() if i else torch.zeros(B, 2, 4, device=dev)
        for t in mtypes(n):
            part = mpartial(vals[:4], known, n)
            x, mk, cd = build_M(ff, ii, n, X, known, part, prev, ii > 0, g[:, i], gK[:, i], keep, MI[t])
            hq = net.trunk(x, mk, cd, torch.full((B,), MI[t], device=dev))
            c, fi = draw(net, hq, gen, t.endswith('S'))
            X[:, MI[t]] = c.double() if fi is None else mid[(t, n)][c, fi]
            known[:, MI[t]] = True
            if t.endswith('S') or t[-2] == 'V':
                vals = dec()
        nfail += int((vals[4] > 0).sum())
        out[:, a:a + n] = torch.stack(vals[:4], -1)
    return out.unbind(-1), dict(M_fail=nfail)


def top_state(st, m6, s6, k6, sk6, S):
    """TopJ input tensors from the (real or generated) 6-d quantities (B, 61)."""
    d = lambda x: x.float()
    g = np.stack([g6(m) for m in m6.cpu().numpy()])
    return dict(m6=d(m6), s6=d(s6), k6=d(k6), zs6=d((s6 - st.g_mu[0]) / st.g_sd[0]), zsk6=d((sk6 - st.g_mu[1]) / st.g_sd[1]),
                g=torch.tensor(g, dtype=torch.float32, device=dev), doy=torch.tensor(np.stack([s['doy'] for s in S]), dtype=torch.float32, device=dev),
                days=torch.zeros(*m6.shape, 6, device=dev))


@torch.no_grad()
def sample_J(net, st, six, S, calm, gen, W=None):
    """TopJ days (B, 61, 6) float64 in time order; W: WModel of the top G-tilt (256 candidates) or None."""
    mid = bins_mid()['J']
    m6, s6 = six[0], six[1]
    X = top_state(st, *six, S)
    B = len(S)
    nc = NC256 if W is not None else 1
    b = torch.arange(B, device=dev).repeat_interleave(nc)
    Q = len(b)
    Cf = torch.tensor(np.stack([[block_q(s, np.array([BSEG[i]]), int(BSEG[i + 1] - BSEG[i]))['C'][0] for i in range(NBLK)] for s in S]),
                      dtype=torch.float32, device=dev) if calm else torch.zeros(B, NBLK, device=dev)
    keep = torch.full((Q,), float(calm), device=dev)
    n6 = torch.full((Q,), N6, device=dev)
    days = torch.zeros(B, N6, 6, dtype=torch.float64, device=dev)
    sd = G13.data()['sst']['sig_d']
    stat = dict(J_fail=0, b_max=0., ess=[])
    for j in range(N6):
        blk = int(np.searchsorted(BSEG, j, side='right') - 1)
        L = int(BSEG[blk + 1] - BSEG[blk])
        pos = torch.tensor([[(j - BSEG[blk]) / 5, float(L == 6)]], dtype=torch.float32, device=dev).expand(Q, 2)
        jj = torch.full((Q,), j, device=dev)
        tau = torch.zeros(Q, 4, dtype=torch.float64, device=dev)
        for k, t in enumerate(JT):
            x, mk, cd = build_J(X, b, jj, n6, tau, k, Cf[b, blk], keep, pos)
            hq = net.trunk(x, mk, cd, torch.full((Q,), k, device=dev))
            c, fi = draw(net, hq, gen, t == 'S5')
            if fi is None:
                sg = 2. * c - 1
            else:
                tau[:, k] = mid[t][c, fi]
        d, fail, bb = solve_log(shape_decode(tau, sg, X['g'][b, j]), m6[b, j], s6[b, j])
        stat['J_fail'] += float(fail.float().mean()) * B
        stat['b_max'] = max(stat['b_max'], float(bb[~fail].max()) if (~fail).any() else 0.)
        if W is not None:
            d = d.view(B, nc, 6)
            p = torch.full((B, nc), 1 / nc, dtype=torch.float64, device=dev)
            if j > 0:
                s = s6.clamp_min(.1)
                dl = days[:, j - 1, 5]
                e = lambda z: z[:, None].expand(-1, nc)
                Bq = torch.stack([e((dl - m6[:, j - 1]) / s[:, j - 1]), (d[..., 0] - m6[:, j, None]) / s[:, j, None], (d[..., 5] - m6[:, j, None]) / s[:, j, None],
                                  (d[..., 0] - dl[:, None]) / sd, e((m6[:, j] - m6[:, j - 1]) / sd),
                                  e((m6[:, j + 1] - m6[:, j]) / sd) if j + 1 < N6 else torch.zeros(B, nc, dtype=torch.float64, device=dev)], -1)
                p = torch.softmax(W.logw_t(phi_top(Bq, W.thr)), -1)
            stat['ess'].append(float((1 / (p ** 2).sum(1)).mean()))
            d = d[torch.arange(B, device=dev), torch.multinomial(p, 1, generator=gen).squeeze(1)]
        days[:, j] = d
        X['days'][:, j] = d.float()
    stat['ess'] = float(np.mean(stat['ess'])) if stat['ess'] else None
    return days, stat


def clean_q(q, m6, s6, k6, sk6):
    """sequence dict without any real wind / solar value below 6 d (NaN), 6-d values as given."""
    nan = lambda a: np.full(len(a), np.nan)
    h = {K: dict(V=nan(x['V']), E=nan(x['E']), Ecs=x['Ecs'], dw=nan(x['V']), dk=nan(x['V'])) for K, x in q['h'].items()}
    Z = np.zeros(len(m6))
    h[144] = dict(V=m6, E=k6 * q['h'][144]['Ecs'], Ecs=q['h'][144]['Ecs'], dw=Z, dk=Z)
    return dict(t0=q['t0'], H=q['H'], ndays=q['ndays'], cs=q['cs'], doya=q['doya'], hoda=q['hoda'], doyi=q['doyi'], h=h,
                given=np.stack([s6, sk6], 1), knob=np.zeros_like(q['knob']), b3=dict(g=g6(m6), Ntot=0.))


def knob_from3(G):
    """DF3's knob channels from the generated 3 h skeleton (24-d windows as core.knob6; quantiles of the 3 h means)."""
    ts, st = G.ts, G.st
    V3, E3, C3 = (ts.hk[3][..., k].cpu().numpy().astype(float) for k in range(3))
    n6 = V3.shape[1] // 48
    kn = np.zeros((G.B, n6, 6))
    for w0 in range(0, n6, 4):
        a, b = w0 * 48, min(n6, w0 + 4) * 48
        x = V3[:, a:b]
        d = x.reshape(G.B, -1, 8).mean(2)
        kn[:, w0:w0 + 4] = np.stack([d.mean(1), d.std(1), *np.quantile(x, [.1, .25, .5], axis=1),
                                     E3[:, a:b].sum(1) / np.maximum(C3[:, a:b].sum(1), 1e-9)], 1)[:, None]
    ts.knob = torch.tensor((kn - st.kn_mu) / st.kn_sd, dtype=torch.float32, device=ts.dev)


# ------------------------------------------------------------------ one batch
def batch(col, seed, seqs, T2, gseed, depth='FULL', free=False):
    """seqs: one source-year sequence per row. free: the column's process without calm (G0 samples). -> generator after the 3 h pass."""
    c = cfg(col)
    calm = c['calm'] and not free
    M = G13.Mods('K-g_K_s%d' % seed if col == 'K-g' else 'K_K_s%d' % seed)
    if c['kind'] != 'K13':
        M.qtag = f"b15_{'smk_' if SMOKE else ''}{c['base0']}_s{seed}"
    wl = ('W5', 'W4', 'W3')
    info, Cb = {}, None
    if c['kind'] != 'K13':
        Cb = np.stack([ST.calm_blocks(q) for q in seqs])
        T2 = Cb
    if c['kind'] in ('J', 'M'):
        st = G13.data()['D']['st']
        gen = torch.Generator(device=dev).manual_seed(gseed + 31)
        S = []
        memo = {}
        for q in seqs:
            S.append(memo.setdefault(id(q), None) or memo.__setitem__(id(q), slim(q)) or memo[id(q)])
        if c['kind'] == 'M':
            six, a = sample_M(load_net(f"{MDIR}/M_{c['base']}_s{seed}.pt", dev), S, calm, gen)
            info.update(a)
        else:
            six = tuple(torch.tensor(np.stack([s[x] for s in S]), dtype=torch.float64, device=dev) for x in ('m6', 's6', 'k6', 'sk6'))
        W = pickle.load(open(f"{MDIR}/Jtilt_{c['base']}_s{seed}.pkl", 'rb')) if c['gt'] else None
        days, a = sample_J(load_net(f"{MDIR}/J_{c['base']}_s{seed}.pt", dev), st, six, S, calm, gen, W)
        info.update(a)
        x6 = [x.cpu().numpy() for x in six]
        rep = [clean_q(q, *[x[k] for x in x6]) for k, q in enumerate(seqs)]
        G = G13.make_gen(M, rep, 1, gseed, T2, calm, wl_levels=wl)
        info['six'], info['days'] = x6, days
    else:
        G = G13.make_gen(M, seqs, 1, gseed, T2, calm, wl_levels=None if depth == 'FULL' else wl)
    if c['kind'] != 'K13':
        G.nb, G.mbm, G.Cb = ST.load_nb(seed), ST.mb_model() if calm else None, Cb if calm else None
    if depth == 'O1':
        from b1.b7_swap import real_state
        G.ts = real_state(G, 24)
        if c.get('nk'):
            G.ts.noknob = True
        G._post(G)
        G13.lower_pass(G, 3)
    elif c['kind'] in ('J', 'M'):
        G.ts.noknob = True
        G._post(G)
        G.ts.hk[24][..., 0] = days.reshape(len(seqs), -1).float()
        for j in range(G.n6):
            G.derive_upper(j)
            for typ, ids in (('K1', [j]), ('K2a', [2 * j, 2 * j + 1]), ('K2b', [2 * j, 2 * j + 1])):
                for i in ids:
                    G.k_split(typ, i)
        G13.lower_pass(G, 3)
    else:
        G._post(G)
        G.skeleton()
    return G, M, info


def finish(G, M):
    G.a6()
    if getattr(G.ts, 'noknob', False):
        knob_from3(G)
    return G13.hourly(G, M)


def run(depth, col, seed, group):
    path = f'{GDIR}/{depth}_{col}_s{seed}_{group}'
    if os.path.exists(f'{path}.json'):
        print(path, 'already done', flush=True)
        return
    old = f'{G13.GDIR}/{depth}_{"K-g_K" if col == "K-g" else "K_K"}_s{seed}_{group}'
    os.makedirs(GDIR, exist_ok=True)
    if col in ('K', 'K-g') and not SMOKE and group in ('hold', 'eval') and os.path.exists(f'{old}.json') and not os.environ.get('B15_REDO'):
        if not os.path.exists(f'{path}.npz'):
            os.symlink(os.path.abspath(f'{old}.npz'), f'{path}.npz')
        json.dump(dict(json.load(open(f'{old}.json')), reused=old), open(f'{path}.json', 'w'), indent=1, default=float)
        print(path, 'reused', old, flush=True)
        return
    t0 = time.time()
    ys, ns = group_years(group)
    if SMOKE:
        ys, ns = ys[:2], 2
    Y_, rows = all_years(), [(Y, j) for Y in ys for j in range(ns)]
    big = group.startswith('y')
    parts, reps, tsk = [], [], 0.
    for a in range(0, len(rows), CHUNK):
        rr = rows[a:a + CHUNK]
        gs = 7 + 1000 * seed + a + (100000 + 1000 * ys[0] if big else 0)
        t1 = time.time()
        torch.cuda.empty_cache() if dev == 'cuda' else None
        G, M, info = batch(col, seed, [Y_[Y] for Y, _ in rr], np.stack([t2_year(Y) for Y, _ in rr]), gs, depth)
        tsk += time.time() - t1
        v, g = finish(G, M)
        Z = dict(v=v.astype(np.float32), V144=G.ts.hk[144][..., 0].cpu().numpy(), V24=G.ts.hk[24][..., 0].cpu().numpy(), V3=G.ts.hk[3][..., 0].cpu().numpy(),
                 S6=np.stack([q['given'][:, 0] for q in G.rep]).astype(np.float32), SK6=np.stack([q['given'][:, 1] for q in G.rep]).astype(np.float32),
                 K6=(G.ts.hk[144][..., 1] / G.ts.hk[144][..., 2].clamp_min(1e-6)).cpu().numpy(),
                 c3=G.ts.c3.cpu().numpy().astype(np.int8), M_b=np.asarray(G.M_b), mdead_row=G.mdead_row.cpu().numpy(), A6=G.ts.A6.cpu().numpy())
        Z['dead_calm'] = G.dead_blk.sum(1).cpu().numpy()
        if hasattr(G, 'logP_b'):
            Z['logP_b'] = G.logP_b
        if not big:
            Z['ghi'] = g.astype(np.float32)
        parts.append(Z)
        try:
            s = G.sreport()
            s.pop('dead_analysis', None)
        except Exception as e:                          # noqa: BLE001
            s = dict(err=repr(e))
        s.update({k: v for k, v in info.items() if k not in ('six', 'days')}, levels={k: dict(dead=v['dead'], n=v['n']) for k, v in G.wst.items()},
                 stats=dict(G.stats))
        reps.append(s)
        print(path, a + len(rr), '/', len(rows), f'{time.time() - t0:.0f}s', {k: s.get(k) for k in ('M_fail', 'J_fail', 'b_max', 'ess')}, flush=True)
        del G
    Z = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    Z.update(years=np.array(ys), nsamp=ns, ndays=np.array([Y_[Y]['ndays'] for Y in ys]))
    np.savez(f'{path}.tmp.npz', **Z)
    os.replace(f'{path}.tmp.npz', f'{path}.npz')
    json.dump(dict(col=col, seed=seed, depth=depth, group=group, years=ys, nsamp=ns, parts=reps, sec=dict(skeleton=tsk, total=time.time() - t0)),
              open(f'{path}.json', 'w'), indent=1, default=float)
    print(path, 'done', f'{time.time() - t0:.0f}s', flush=True)


# ------------------------------------------------------------------ G0 samples + calm q
def g0q(col, seed, ny=200):
    import b1.b4_q as Q4
    from b1.b4core import level_np
    tag = f"b15_{'smk_' if SMOKE else ''}{col}_s{seed}"
    if os.path.exists(f'{OUT}/b9_q_{tag}.pt'):
        print('g0q', tag, 'already done', flush=True)
        return
    t0 = time.time()
    ny = 20 if SMOKE else ny
    D = G13.data()['D']
    yrs = D['yr_tr']
    f = f'{GDIR}/G0_{col}_s{seed}.npz'
    os.makedirs(GDIR, exist_ok=True)
    if not os.path.exists(f):
        P = {k: [] for k in ('V144', 'V24', 'V12', 'V6', 'V3', 'S6')}
        idx = np.arange(ny) % len(yrs)
        for a in range(0, ny, CHUNK):
            ii = idx[a:a + CHUNK]
            G, M, _ = batch(col, seed, [yrs[k] for k in ii], np.zeros((len(ii), NBLK)), 6000 + a + 1000 * seed, free=True)
            for K in (144, 24, 12, 6, 3):
                P[f'V{K}'].append(G.ts.hk[K][..., 0].cpu().numpy())
            P['S6'].append(np.stack([q['given'][:, 0] for q in G.rep]))
            print('g0', tag, a + len(ii), f'{time.time() - t0:.0f}s', flush=True)
            del G
        np.savez(f'{f}.tmp.npz', **{k: np.concatenate(v) for k, v in P.items()}, year_idx=idx)
        os.replace(f'{f}.tmp.npz', f)
    Z = dict(np.load(f))
    thr, KS, rows = D['sc_formal'], (24, 12, 6), []
    for n, yi in enumerate(Z['year_idx']):
        V = {K: Z[f'V{K}'][n] for K in (144, 24, 12, 6, 3)}
        q = dict(yrs[yi], given=np.stack([Z['S6'][n], np.zeros(N6)], 1))
        c3, R = (V[3] < CALM).astype(float), {}
        for K in KS:
            X, Y, pos, mon = level_np(V, q, K, thr)
            R[K] = (np.concatenate([X, c3[:len(X) * (K // 3)].reshape(len(X), -1).mean(1)[:, None]], 1), Y, pos, mon)
        rows.append(R)
    Q4.dev, Q4.NTR, Q4.QNet = dev, int(round(.9 * len(rows))), B9.qnet10          # as b9_q.main
    res, nets = {}, {}
    for K in KS:
        nets[K], res[str(K)] = Q4.train_q(K, 'cat', rows)
        cb = Q4.calib(rows[Q4.NTR:], nets, K)
        sig = 0.
        if cb['cov90'] < .75:
            fits = {s: Q4.calib(rows[:Q4.NTR:6], nets, K, s)['nll'] for s in (2, 4, 6, 8, 12, 16, 24, 32, 44, 60, 80, 108, 140)}
            sig = float(min(fits, key=fits.get))
        nets[K].sigma = sig
        res[f'calib_{K}'], res[f'sigma_{K}'] = cb, sig
    torch.save({K: dict(sd=nets[K].state_dict(), kind='cat', sigma=nets[K].sigma) for K in KS}, f'{OUT}/b9_q_{tag}.pt')
    json.dump(res, open(f'{OUT}/b9_q_{tag}.json', 'w'), indent=1)
    print('g0q', tag, f'{time.time() - t0:.0f}s', res, flush=True)


def gtilt(base, seed, ny=200):
    """top G-tilt of TopJ: its own samples on the training years (real 6-d quantities, no calm) vs the real training years (B6 section 4)."""
    from b1.b6_w import fit_level
    from b1.b6core import PHI_TOP_NAMES
    f = f'{MDIR}/Jtilt_{base}_s{seed}'
    if os.path.exists(f'{f}.pkl'):
        return
    D, sst = G13.data()['D'], G13.data()['sst']
    yrs = D['yr_tr']
    idx = np.arange(ny) % len(yrs)
    SL = [slim(q) for q in yrs]
    S = [SL[k] for k in idx]
    six = tuple(torch.tensor(np.stack([s[x] for s in S]), dtype=torch.float64, device=dev) for x in ('m6', 's6', 'k6', 'sk6'))
    net = load_net(f'{MDIR}/J_{base}_s{seed}.pt', dev)
    days, stat = sample_J(net, D['st'], six, S, False, torch.Generator(device=dev).manual_seed(555 + seed))
    V = days.reshape(ny, -1).cpu().numpy()
    ph = lambda v, m, s: phi_top_np(v.astype(np.float64), m, s, sst['sig_d'])
    C = dict(rtr=np.concatenate([ph(q['h'][24]['V'], q['h'][144]['V'], q['given'][:, 0]) for q in yrs]),
             rho=np.concatenate([ph(q['h'][24]['V'], q['h'][144]['V'], q['given'][:, 0]) for q in D['yr_ho']]))
    g = [ph(V[n], S[n]['m6'], S[n]['s6']) for n in range(ny)]
    C['gtr'], C['gho'] = np.concatenate(g[:int(.9 * ny)]), np.concatenate(g[int(.9 * ny):])
    r, m = fit_level({k: {'top': v} for k, v in C.items()}, 'top', PHI_TOP_NAMES)
    pickle.dump(m['tilt'], open(f'{f}.pkl', 'wb'))
    json.dump(dict(stat=stat, tilt=r['tilt']), open(f'{f}.json', 'w'), indent=1, default=float)
    print('gtilt', base, seed, {k: r['tilt'][k] for k in ('J', 'on', 'auc', 'lam')}, stat, flush=True)


def exact():
    """the same seeds with the original and with the fast search: every generated number has to be identical."""
    R, bad = {}, 0
    for col, depth, Ys in (('K', 'O1', (2019, 2020) * 4), ('K-g', 'FULL', (2019, 2020) * 3)):
        O, t = [], []
        for fast in (False, True):
            set_fast(fast)
            torch.manual_seed(0), np.random.seed(0)
            t0 = time.time()
            G, M, _ = batch(col, 0, [all_years()[Y] for Y in Ys], np.stack([t2_year(Y) for Y in Ys]), 7, depth)
            t.append(time.time() - t0)
            O.append({**{f'V{K}': G.ts.hk[K][..., 0].cpu().numpy() for K in (24, 12, 6, 3)}, 'E3': G.ts.hk[3][..., 1].cpu().numpy(), 'c3': G.ts.c3.cpu().numpy(),
                      'dead': G.mdead_row.cpu().numpy()})
            del G
        d = {k: int((O[0][k] != O[1][k]).sum()) for k in O[0]}
        bad += sum(d.values())
        R[f'{depth}_{col}'] = dict(rows=len(Ys), n_different=d, dead=O[0]['dead'].sum(0).tolist(), sec_slow=t[0], sec_fast=t[1])
        print('exact', col, R[f'{depth}_{col}'], flush=True)
    json.dump(R, open(f'{ODIR}/check_exact.json', 'w'), indent=1)
    if bad:
        sys.exit('fast search differs from the original')


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'run':
        for grp in a[4].split(','):
            run(a[1], a[2], int(a[3]), grp)
    elif a[0] == 'g0q':
        g0q(a[1], int(a[2]))
    elif a[0] == 'gtilt':
        gtilt(a[1], int(a[2]))
    elif a[0] == 'exact':
        exact()
