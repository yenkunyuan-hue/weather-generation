"""B13 generation with a module set below the daily mean.

User decision 2026-12-14: the lower G-tilt is NOT refit (r1 = the existing weights in every set); generation only for ft
(+K columns: mix); O3 only for columns whose DF3 differs; K / ALL / K-g / ALL-g 3 seeds, the other columns seed 0.
G0 (200 training years of the column's no-calm process) is only made for the -g columns' calm q.
Sets: COL_READING_sSEED (READING = K for K / K-g, zs | ft for the pretrained columns, mix | ft for the +K columns);
K0 / K0-g = the existing VS-t2 modules (b9low W3-5, b6_low A6 / K, df3m, p_V nod, p_V2 count, G-tilt r1, q VS-t2).
  -g columns: annual calm given (the existing VS-t2 process: T2 month targets, M_b, p_V2 DP to M_b, calm lookahead q, tau, eps).
  others   : no annual calm: per-day counts drawn day by day from the count model (no DP), arrangement by the p_V chain, no q,
             no T2, no M_b; G-tilt kept (top: P3's; lower: the set's own refit, K0: r1).
Depths
  O3   real Kasso 3 h means (and everything above) -> the set's A6 -> the set's DF3
  O1   real Kasso daily means (and above) -> states -> W3 / W4 / W5 (+ K1..K5 solar) -> A6 -> DF3
  FULL P3 TopNet (frozen) with P3's G-tilt top weight (-g: + P3 top calm lookahead and T2) -> the set's lower chain -> DF3
  G0   FULL without the lower G-tilt, 200 training years, no DF3 (samples for the lower G-tilt refit)
  L24 / L12 / L6 / L3   calm locate (6.3) on K0 / K0-g: real values down to that level, model below
Source years: hold = 2019-2020 x 8, eval = 2021-2025 x 8, train = 2005-2018 x 2 (user decision 2026-12-14). Sampling seed = the
set's training seed (K0: 0, 1, 2), the same in every column. Dead end -> least-violating token, counted (no re-generation).

python -m b1.b13_gen run DEPTH SET GROUP          -> b1/out/b13/gen/{DEPTH}_{SET}_{GROUP}.npz (+ .json)
python -m b1.b13_gen g0 SET                       -> b1/out/b13/gen/G0_{SET}.npz
python -m b1.b13_gen wfit SET                     -> b1/out/b13/w/{SET}.pkl (lower G-tilt refit; top = r1)
python -m b1.b13_gen qfit SET                     -> b1/out/b9_q_b13_{SET}.pt (-g sets: lower calm q on the set's G0 samples)
"""
import os

os.environ.setdefault('B9_MAXTRY', '0')
os.environ.setdefault('B9_EXACT', '2')

import copy            # noqa: E402
import json            # noqa: E402
import pickle          # noqa: E402
import sys             # noqa: E402
import time            # noqa: E402

import numpy as np     # noqa: E402
import torch           # noqa: E402

import b1.b10_tst as TST                         # noqa: E402  (registers VS2 / p_V2)
import b1.b6_gen as G6                           # noqa: E402
import b1.b9_gen as B9                           # noqa: E402
from b1.b10_pv2 import NC, day_T, day_feats, draw_arr, load_pv2   # noqa: E402
from b1.b4core import NBLK, SU                   # noqa: E402
from b1.b9_state import B3, x_of                 # noqa: E402
from b1.core import CALM                         # noqa: E402
from b1.prep import OUT                          # noqa: E402

dev = G6.dev
SMOKE = bool(os.environ.get('B13_SMOKE'))
GDIR, WDIR = (f'{OUT}/b13/smk/gen', f'{OUT}/b13/smk/w') if SMOKE else (f'{OUT}/b13/gen', f'{OUT}/b13/w')
DFSTEPS = 100
NS = dict(hold=8, eval=8, train=2, e21=8)          # e21: eval year 2021 only (quick table, user 2026-12-15)
COLNAME = 'VS-t2'
FREE = {'on': True}


# ============================================================ module sets
def parse(set_):
    col, reading, s = set_.rsplit('_', 2)
    return col, reading, int(s[1:])


def gcol(col):
    return col.endswith('-g') or col == 'K0-g'


def files(col, reading, seed):
    import b1.b13_train as T
    base = {'K-g': 'K', 'ALL-g': 'ALL', 'ALL40-g': 'ALL40'}.get(col, col)
    stage = {'K': 'K', 'zs': 'zs', 'mix': 'zs', 'ft': 'ft'}[reading]
    f = lambda c, m, st, G: f'{T.ODIR}/{c}_{m}_{st}_s{seed}_{G}.pt'
    out = {}
    if base == 'ALL-DF':
        for m in ('low', 'pv', 'pc'):
            out[m] = (('K', 'K'), m)
        out['df'] = (('ALL', stage), 'df')
    elif base in ('ALL40-DF', 'ALL40-A6DF'):                    # check 2026-12-16: K's lower chain + ALL40's DF3 (is ALL-DF's < 3 h excess from the 80k DF3?)
        for m in ('low', 'pv', 'pc'):
            out[m] = (('K', 'K'), m)
        out['df'] = (('ALL40', stage), 'df')
    else:
        for m in ('low', 'df', 'pv', 'pc'):
            out[m] = ((base, stage), m)
        if base == 'K-L':                       # p_V / p_V2 have no L size: K-L uses K's (user 2026-12-15)
            for m in ('pv', 'pc'):
                out[m] = (('K', 'K'), m)
    R = {}
    for m, ((c, st), _) in out.items():
        sz = T.COLS[c]['size']
        if m == 'low':
            R[m] = ({G: f(c, m, st, G) for G in ('W3', 'W4', 'W5', 'A6', 'K')}, sz)
        else:
            R[m] = (f(c, m, st, 'all'), sz)
    if base == 'ALL40-A6DF':                    # check 2026-12-16: A6 and DF3 from ALL40; W3-W5, solar K, p_V, p_V2 from K
        R['low'][0]['A6'] = f('ALL40', 'low', stage, 'A6')
    return R


class Mods:
    """lnets {W3, W4, W5, A6, K}, df (net, sd), pm (p_V nod), cm (p_V2 count), w (G-tilt pkl), q (lower calm q, -g only)."""

    def __init__(self, set_):
        self.set = set_
        col, reading, seed = parse(set_)
        self.col, self.reading, self.seed = col, reading, seed
        models = B9.load_models()
        pm0, cm0 = models[('V', False)], load_pv2()
        if col in ('K0', 'K0-g'):
            nets, _ = G6.load_low()
            ln = B9.low_nets()
            self.lnets = {G: (ln[G] if G in ln else nets[G]) for G in ('W3', 'W4', 'W5', 'A6', 'K')}
            from b1.b3_eval import dfnet
            self.df, self.sd, _ = dfnet('df3m')
            self.pm, self.cm = pm0, cm0
            self.wpkl = f'{OUT}/b6_w_r1.pkl'
            self.qtag = 'VS-t2'
        else:
            import b1.b13_train as T
            F = files(col, reading, seed)
            fl, sz = F['low']
            self.lnets = {}
            for G, f in fl.items():
                n, _ = T.load_net('low', f, sz)
                self.lnets[G] = n.eval()
            n, _ = T.load_net('df', F['df'][0], F['df'][1])
            self.df = n.eval()
            self.sd = torch.load(f'{OUT}/df_best.pt', map_location='cpu')['sd']
            self.pm = copy.copy(pm0)
            n, ck = T.load_net('pv', F['pv'][0])
            self.pm.net = n.cpu().eval()
            self.cm = copy.copy(cm0)
            n, ck = T.load_net('pc', F['pc'][0])
            self.cm.net = n.cpu().eval()
            self.wpkl = f'{OUT}/b6_w_r1.pkl'          # user decision 2026-12-14: lower G-tilt not refit, r1 everywhere
            self.qtag = f'b13_{set_}' + ('_smk' if SMOKE else '')
        self.models = dict(models)
        self.models[('V', False)] = self.pm


def wset_of(set_):
    """the set whose lower G-tilt refit applies: -g columns share it with the column without -g; ALL-DF uses K's lower chain."""
    col, reading, seed = parse(set_)
    if col == 'K-g':
        return f'K_K_s{seed}'
    if col == 'ALL-g':
        return f'ALL_{reading}_s{seed}'
    if col == 'ALL40-g':
        return f'ALL40_{reading}_s{seed}'
    if col in ('ALL-DF', 'ALL40-DF', 'ALL40-A6DF'):
        return f'K_K_s{seed}'
    return set_


def year_states_free(cm, pm, q, dm, rng):
    """no annual calm: per-day counts drawn day by day from the count model (given the previous day's last state), arrangement
    by the p_V chain with exactly that count (b10_pv2 draw_arr)."""
    nd = len(dm)
    X, pos, doy = x_of(q, 'V', dm)
    p1 = pm.table(X, pos, doy)[:, :, 0].reshape(nd, 8, 2)
    F0, F1 = day_feats(q, dm, np.zeros(nd)), day_feats(q, dm, np.ones(nd))
    LPC = np.stack([cm.logp(F0, dm), cm.logp(F1, dm)], 1)
    c = np.zeros(nd * 8, int)
    cp = 0
    for d in range(nd):
        T = day_T(p1[d], LPC[d])[cp].ravel()
        k = rng.choice(len(T), p=T / T.sum())
        n, cl = divmod(k, 2)
        c[d * 8:(d + 1) * 8] = draw_arr(p1[d], cp, n, cl, rng)
        cp = int(cl)
    return c


def states_v2(self, real_M=False):
    if not FREE['on']:
        return ORIG_STATES(self, real_M)
    pm = self.smodels[('V', B9.USE_D)]
    C = []
    for k, q in enumerate(self.rep):
        nd = q['ndays']
        dm = self.ts.hk[24][k, :nd, 0].cpu().numpy().astype(float)
        c = year_states_free(self.cm2, pm, q, dm, self.srng)
        self.M_b[k] = [c[B3[b]:min(B3[b + 1], nd * 8)].sum() for b in range(NBLK)]
        C.append(c)
    self._put_states(C)
    self._day_check()


ORIG_STATES = TST.TSTop.states_v2
TST.TSTop.states_v2 = states_v2


def install(M):
    """route the module loaders of the generator code to the set."""
    TST.load_pv2 = lambda: M.cm
    B9.low_nets = lambda: {G: M.lnets[G] for G in ('W3', 'W4', 'W5')}


# ============================================================ data / targets
_D = {}


def data():
    if not _D:
        D, sst = G6.load_all()
        _D.update(D=D, sst=sst, M=G6.load_m(dev), Zt=np.load(f'{OUT}/b5_targets.npz'))
    return _D


def group_seqs(group):
    D = data()['D']
    if group == 'hold':
        return list(D['yr_ho']), [2019, 2020]
    if group == 'eval':
        ys = list(range(2021, 2026))
        return [D['ev'][Y] for Y in ys], ys
    if group == 'e21':
        return [D['ev'][2021]], [2021]
    return list(D['yr_tr']), list(D['yr_tr_years'])


def t2_of(group, years):
    Dd = data()
    Zt = Dd['Zt']
    if group in ('eval', 'e21'):
        zi = [list(Zt['years']).index(Y) for Y in years]
        return Zt['T2'][zi]
    if group == 'hold':
        return Zt['T2_ho']
    if 'T2tr' not in Dd:
        from b1.b6p import train_T2
        Dd['T2tr'] = train_T2(Dd['D'])
    return Dd['T2tr']


# ============================================================ generator
def make_gen(M, seqs, nsamp, seed, T2, calm, wlow=True, wl_levels=None):
    from b1.b6_eval import LV_ALL
    Dd = data()
    D, sst = Dd['D'], Dd['sst']
    install(M)
    top, (nets, _) = G6.load_top(), G6.load_low()
    nets = dict(nets)
    nets.update(M.lnets)
    sel, hist = G6.load_sel_hist()
    W = pickle.load(open(M.wpkl if wlow else f'{OUT}/b6_w_r1.pkl', 'rb'))['tilt']      # G0: P3's top weight only
    wt = [W['top']]
    wl = {s: [W[s]] for s in (3, 4, 5)} if wlow else None
    T = torch.tensor(np.repeat(T2, nsamp, 0), dtype=torch.float32)
    qn_top = qn_low = None
    tau = eps = 0
    if calm:
        from b1.b6p import choose_tau, eps_units
        tau, eps = choose_tau()[0], eps_units()
        qn_top = G6.load_q6('G1tilt')
        qn_low = B9.load_q9(M.qtag)
    FREE['on'] = not calm
    post = B9.state_post(COLNAME, M.models, B9.load_feas(), qn_top, qn_low, tau, eps, calm=calm, lnets=None)
    cls = B9.make_retry_state(G6.Gen6, post)
    wl_ = (wl_levels if wl_levels is not None else LV_ALL) if calm else ()
    G = cls(top, nets, sel, hist, D['bins6'], D['a6'], D['st'], seqs, nsamp, dev, seed, D['sc_formal'], T, qn_top, Dd['M'], sst, wl=wl_, wtop=wt, wlow=wl)
    return G


@torch.no_grad()
def hourly(G, M):
    from b1.b2_df import cond2
    from b1.df import sample
    ts, rp = G.ts, G.rep
    D = data()['D']
    H = int(ts.nh.max())
    cs = torch.tensor(np.stack([q['cs'][:H] for q in rp]), dtype=torch.float32, device=dev)
    cond = cond2(ts, D['a6'], cs)
    gen = torch.Generator(device=dev).manual_seed(13 + 1000 * M.seed)
    vs, gs = [], []
    for a in range(0, len(rp), 8):
        d, dk = sample(M.df, cond[a:a + 8], cs[a:a + 8], M.sd, DFSTEPS, 0.0, gen)
        X = ts.hk[3][a:a + 8, :H // 3]
        V3 = X[..., 0].repeat_interleave(3, 1)
        k3 = torch.where(X[..., 2] > 0, X[..., 1] / X[..., 2].clamp_min(1e-6), torch.zeros_like(X[..., 1])).repeat_interleave(3, 1)
        vs.append((V3 * (1 + d)).cpu().numpy()), gs.append((k3 * (1 + dk) * cs[a:a + 8]).cpu().numpy())
    return np.concatenate(vs), np.concatenate(gs)


def save(G, M, v, g, path, years, nsamp, extra):
    os.makedirs(GDIR, exist_ok=True)
    Z = dict(v=v.astype(np.float32), ghi=g.astype(np.float32), years=np.array(years), nsamp=nsamp,
             ndays=np.array([q['ndays'] for q in G.rep[::nsamp]]))
    for K in (144, 24, 12, 6, 3):
        Z[f'V{K}'] = G.ts.hk[K][..., 0].cpu().numpy().astype(np.float32)
    Z['A6'] = G.ts.A6.cpu().numpy().astype(np.float32)
    if hasattr(G.ts, 'c3'):
        Z['c3'] = G.ts.c3.cpu().numpy().astype(np.int8)
    for a in ('mdead_row',):
        if hasattr(G, a):
            Z[a] = getattr(G, a).cpu().numpy()
    if hasattr(G, 'M_b'):
        Z['M_b'] = np.asarray(G.M_b)
    Z.update(extra)
    tmp = f'{path}.tmp.npz'
    np.savez(tmp, **Z)
    os.replace(tmp, f'{path}.npz')


@torch.no_grad()
def lower_pass(G, s0, real_c=False):
    """b7_swap.lower_pass plus the calm lookahead's per-block begin (as in Gen.skeleton's second loop).
    real_c: states = the real 3 h states (6.3 depths L12 / L6 / L3, user 2026-12-15), not drawn by p_V2."""
    from b1.b7_swap import SPL, n_of, block_range, BLK6
    if real_c:
        G.smode = 'oracle'
    G.set_run()
    if real_c:
        G.real_states()
    for s in (3, 4, 5):
        if s < s0:
            continue
        kp = SPL[s][1]
        for i in range(n_of(kp, G.H)):
            j6 = i * kp // 144
            G.cur_blk = int(BLK6[min(j6, 60)])
            if i == block_range(kp, G.cur_blk)[0]:
                G.lex.zero_()
                if f'W{s}' in G.wl and getattr(G, 'look', None) is not None:
                    G.look.begin(f'W{s}', G.cur_blk, G.T)
            G.cur = (j6, i if s == 5 else None)
            G.w_split4(s, i)
            G.k_split(f'K{s}', i)


def run(depth, set_, group):
    from b1.b7_swap import real_state
    if os.path.exists(f'{GDIR}/{depth}_{set_}_{group}.json') and os.path.exists(f'{GDIR}/{depth}_{set_}_{group}.npz'):
        print(depth, set_, group, 'already done', flush=True)        # re-running a job continues where it stopped
        return
    t0 = time.time()
    M = Mods(set_)
    calm = gcol(M.col)
    seqs, years = group_seqs(group)
    ns = NS[group]
    T2 = t2_of(group, years)
    seed = 7 + 1000 * M.seed
    rep = dict(set=set_, depth=depth, group=group, calm=calm, nsamp=ns, years=years)
    if depth == 'FULL':
        G = make_gen(M, seqs, ns, seed, T2, calm)
        G._post(G)
        G.skeleton()
    else:
        real_from = {'O3': 3, 'O1': 24, 'L24': 24, 'L12': 12, 'L6': 6, 'L3': 3}[depth]
        G = make_gen(M, seqs, ns, seed, T2, calm, wl_levels=('W5', 'W4', 'W3'))
        G.ts = real_state(G, real_from)
        G._post(G)
        s0 = {24: 3, 12: 4, 6: 5, 3: 6}[real_from]
        real_c = depth in ('L12', 'L6', 'L3')
        rep['states'] = 'real' if real_c else 'p_V2'
        if s0 <= 5:
            lower_pass(G, s0, real_c)
        else:
            lower_pass(G, 9, real_c)      # states only (reported); nothing below 3 h but A6 / DF3
    tsk = time.time() - t0
    G.a6()
    v, g = hourly(G, M)
    try:
        rep['state'] = G.sreport()
    except Exception as e:                # noqa: BLE001
        rep['state_err'] = repr(e)
    rep['sec'] = dict(skeleton=tsk, total=time.time() - t0)
    extra = dict(viol_share=np.asarray(G.viol_share()) if hasattr(G, 'viol_share') else np.nan)
    path = f'{GDIR}/{depth}_{set_}_{group}'
    save(G, M, v, g, path, years, ns, extra)
    json.dump(rep, open(f'{path}.json', 'w'), indent=1, default=float)
    print(depth, set_, group, f'{time.time() - t0:.0f}s', 'dead', rep.get('state', {}).get('dead_per_year'), flush=True)


def g0(set_, ny=None, seed0=6000):
    """unweighted-lower training-year samples (P3 top with its G-tilt top weight, no calm), for the lower G-tilt refit."""
    if os.path.exists(f'{GDIR}/G0_{set_}.npz'):
        print('g0', set_, 'already done', flush=True)
        return
    t0 = time.time()
    ny = ny or (25 if SMOKE else 200)
    M = Mods(set_)
    D = data()['D']
    yrs = D['yr_tr']
    idx = [k % len(yrs) for k in range(ny)]
    out = {f'V{K}': [] for K in (144, 24, 12, 6, 3)}
    T2 = t2_of('train', D['yr_tr_years'])
    for a in range(0, ny, 25):
        ii = idx[a:a + 25]
        G = make_gen(M, [yrs[k] for k in ii], 1, seed0 + a, T2[ii], False, wlow=True)   # the column's no-calm process (q samples)
        G._post(G)
        G.skeleton()
        for K in out:
            out[K].append(G.ts.hk[int(K[1:])][..., 0].cpu().numpy())
        print('g0', set_, a + len(ii), f'{time.time() - t0:.0f}s', flush=True)
    Z = {k: np.concatenate(v) for k, v in out.items()}
    Z['year_idx'] = np.array(idx)
    os.makedirs(GDIR, exist_ok=True)
    np.savez(f'{GDIR}/G0_{set_}.npz', **Z)


def wfit(set_):
    from b1.b6_w import collect, fit_level
    from b1.b6core import PHI_LOW_NAMES, load_w, site_stats
    D = data()['D']
    Z = dict(np.load(f'{GDIR}/G0_{set_}.npz'))
    C = collect(D, Z, site_stats())
    W = load_w('r1')
    R = {}
    for lvl in (3, 4, 5):
        r, m = fit_level(C, lvl, PHI_LOW_NAMES)
        R[str(lvl)] = r
        for k in ('cls', 'tilt'):
            W[k][lvl] = m[k]
        print(set_, lvl, {k: dict(J=round(r[k]['J'], 4), on=r[k]['on'], auc=round(r[k]['auc'], 3)) for k in ('cls', 'tilt')}, flush=True)
    os.makedirs(WDIR, exist_ok=True)
    pickle.dump(W, open(f'{WDIR}/{set_}.pkl', 'wb'))
    json.dump(R, open(f'{WDIR}/{set_}.json', 'w'), indent=1, default=float)


def qfit(set_):
    """-g sets: the lower calm q (b9_q: levels 24 / 12 / 6, input + low-state share) on the set's G0 samples."""
    import b1.b9_q as Q9
    tmpcol = f'b13_{set_}' + ('_smk' if SMOKE else '')
    if os.path.exists(f'{OUT}/b9_q_{tmpcol}.pt'):
        print('qfit', set_, 'already done', flush=True)
        return
    Z = dict(np.load(f'{GDIR}/G0_{wset_of(set_)}.npz'))
    c3 = (Z['V3'] < CALM).astype(np.int8)
    np.savez(f'{OUT}/b9_grun_{tmpcol}_0.npz', **Z, c3=c3)
    Q9.main(tmpcol)                                    # -> b1/out/b9_q_b13_{SET}.pt (read by b9_gen.load_q9)
    os.remove(f'{OUT}/b9_grun_{tmpcol}_0.npz')


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'run':
        for grp in sys.argv[4].split(','):
            run(sys.argv[2], sys.argv[3], grp)
    elif cmd == 'g0':
        g0(sys.argv[2])
    elif cmd == 'wfit':
        wfit(sys.argv[2])
    elif cmd == 'qfit':
        qfit(sys.argv[2])
    elif cmd == 'smoke':                  # B13_SMOKE=1: the trained-set path on the smoke models
        g0('K_K_s0'), qfit('K-g_K_s0')
        run('O1', 'K-g_K_s0', 'hold')
        run('FULL', 'S8_ft_s0', 'hold')
        run('O3', 'ALL+K_mix_s0', 'hold')
        run('O1', 'K_K_s0', 'hold')
    elif cmd == 'g0q':                    # g0q SET QSET: the column's no-calm training-year samples -> calm q of the -g set
        g0(sys.argv[2])
        qfit(sys.argv[3])
    elif cmd == 'g0fit':                  # g0fit SET [QSET ...]: G0 samples -> lower G-tilt refit -> calm q of the -g sets sharing it
        g0(sys.argv[2])
        wfit(sys.argv[2])
        for qs in sys.argv[3:]:
            qfit(qs)
