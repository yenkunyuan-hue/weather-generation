"""B20 section 3 trend table: for every checkpoint of a column, 2019 and 2020 x 4 samples, real daily means + real n_L -> 3-h skeleton
(no DF3), same random numbers for every row. States: b13's O-1d state models with the day count forced to the real n_L (the pattern is
drawn with exactly that count; S1 / C12 use it, F / C24 / C24s only its counts). Rows: real, S1, then one per checkpoint.
Runs beside the training job and watches b1/out/b20/m/COL@STEP.pt; stops when COL.json exists and every checkpoint is read.
python -m b1.b20_trend COL      -> b1/out/b20/trend_COL.md, trend_COL.json"""
import glob
import json
import os
import re
import sys
import time

import numpy as np
import torch

os.environ.setdefault('B9_EXACT', '2')
import b1.b13_gen as G13          # noqa: E402
import b1.b20_gen as BG           # noqa: E402
from b1.core import CALM          # noqa: E402
from b1.prep import OUT           # noqa: E402

SM = bool(os.environ.get('B20_SMOKE'))
O = f'{OUT}/b20' + ('/smk' if SM else '')
MD = f'{OUT}/b20/m' + ('/smk' if SM else '')
STEP = lambda f: int(re.search(r'@(\d+)', f).group(1))
NS, SEED = 4, 20020


def forced(G, q, dm, nreal, rng):
    """year_states_free with the day count fixed to the real one (falls back to the free draw if the count model gives it 0)."""
    pm, cm = G.smodels[('V', G13.B9.USE_D)], G.cm2
    nd = len(dm)
    X, pos, doy = G13.x_of(q, 'V', dm)
    p1 = pm.table(X, pos, doy)[:, :, 0].reshape(nd, 8, 2)
    F0, F1 = G13.day_feats(q, dm, np.zeros(nd)), G13.day_feats(q, dm, np.ones(nd))
    LPC = np.stack([cm.logp(F0, dm), cm.logp(F1, dm)], 1)
    c = np.zeros(nd * 8, int)
    cp, nf = 0, 0
    for d in range(nd):
        T = G13.day_T(p1[d], LPC[d])[cp].ravel().copy()
        keep = (np.arange(len(T)) // 2) == nreal[d]
        if T[keep].sum() > 0:
            T = np.where(keep, T, 0.)
        else:
            nf += 1
        k = rng.choice(len(T), p=T / T.sum())
        n, cl = divmod(k, 2)
        c[d * 8:(d + 1) * 8] = G13.draw_arr(p1[d], cp, n, cl, rng)
        cp = int(cl)
    return c, nf


def skeleton(col, ck, group='hold', ns=NS, force=True):
    BG.install(col, ck)
    Mods = G13.Mods
    if ck is not None:
        BG.patch_mods(G13, ck)
    try:
        from b1.b7_swap import real_state
        torch.manual_seed(SEED), np.random.seed(SEED)
        M = G13.Mods('K_K_s0')
        seqs, years = G13.group_seqs(group)
        T2 = G13.t2_of(group, years)
        G = G13.make_gen(M, seqs, ns, SEED, T2, G13.gcol(M.col), wl_levels=('W5', 'W4', 'W3'))
        G.ts = real_state(G, 24)
        G._post(G)
        rng = np.random.default_rng(SEED)
        C, nL, nfb = [], [], 0
        for k, q in enumerate(G.rep):
            nd = q['ndays']
            dm = G.ts.hk[24][k, :nd, 0].cpu().numpy().astype(float)
            nr = (np.asarray(q['h'][3]['V'][:nd * 8]) < CALM).reshape(nd, 8).sum(1)
            c, nf = forced(G, q, dm, nr, rng)
            C.append(c), nL.append(nr)
            nfb += nf
        sr = G.set_run

        def set_run():                                  # set_run redraws the states (smode VS): put the forced ones back after it
            sr()
            G._put_states(C)
        if force:
            G.set_run = set_run
            G._put_states(C)
        G13.lower_pass(G, 3, False)
        chk = (G.ts.c3.cpu().numpy()[:, :len(C[0])].reshape(len(C), -1, 8).sum(-1)[:, :len(nL[0])] == np.stack([n[:len(nL[0])] for n in nL])).mean()
        V3 = G.ts.hk[3][..., 0].cpu().numpy()
        dead = G.mdead_row.cpu().numpy()
        nL = [(G.ts.c3.cpu().numpy()[k, :q['ndays'] * 8].reshape(-1, 8).sum(1)) for k, q in enumerate(G.rep)] if not force else nL
        return dict(years=years, V3=V3, c3=G.ts.c3.cpu().numpy(), nL=nL, dead=dead, rep=G.rep, nfb=nfb, csdead=BG.STAT['csdead'], chk=float(chk))
    finally:
        G13.Mods = Mods


def runs(x):
    z = np.concatenate([[0], x.astype(int), [0]])
    d = np.diff(z)
    s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    k = (s > 0) & (e < len(x))
    return s[k], (e - s)[k]


def met(m, mr, nL, pat, q, dead):
    nd = len(nL)
    m, mr = m[:nd * 8].astype(float), mr[:nd * 8].astype(float)
    yf = nd / 365.
    o = {}
    lo = m < CALM
    a, b = m[0::2], m[1::2]
    mix = (a < CALM) != (b < CALM)
    d6 = np.abs((a + b) / 2 - CALM)
    o['p_mix12'] = float(mix[(d6 >= 1) & (d6 < 2)].mean()) if ((d6 >= 1) & (d6 < 2)).any() else np.nan
    o['mix1'] = float((mix & (d6 >= 1)).sum() / yf)
    m12, c12 = m.reshape(-1, 4).mean(1), lo.reshape(-1, 4).sum(1)
    o['conf12'] = float((((m12 > CALM + 1) & (c12 >= 2)) | ((m12 < CALM - 1) & (c12 <= 2))).sum() / yf)
    o['_m12'], o['_c12'] = m12, c12
    o['_m6'], o['_c6'] = (a + b) / 2, mix.astype(int) + ((a < CALM) & (b < CALM)) * 2
    dm = np.diff(m)
    o['sw'] = float((lo[1:] != lo[:-1]).sum() / yf)
    _, Ll = runs(lo)
    _, Lh = runs(~lo)
    o['low12'], o['high12'] = float((Ll <= 2).sum() / yf), float((Lh <= 2).sum() / yf)
    dsw = ~lo[:-1] & lo[1:]
    o['dmd50'] = float(np.median(dm[dsw])) if dsw.any() else np.nan
    o['dm3'] = float((np.abs(dm) > 3).sum() / yf)
    o['dm_sd'] = float(dm.std())
    o['thr'] = float((np.abs(m - CALM) < .3).mean())
    o['r12'] = float(m.reshape(-1, 4).std(1).mean() / mr.reshape(-1, 4).std(1).mean())
    o['r24'] = float(m.reshape(-1, 8).std(1).mean() / mr.reshape(-1, 8).std(1).mean())
    dd = lo.reshape(nd, 8).sum(1) - nL
    o['day_abs'], o['day_exact'] = float(np.abs(dd).mean()), float((dd == 0).mean())
    mon = (np.datetime64(str(q['t0'])[:10], 'D') + np.arange(nd)).astype('datetime64[M]').astype(int)
    o['mon_abs'] = float(np.mean([abs(dd[mon == u].sum()) for u in np.unique(mon)]))
    o['pat_last'] = float((pat[:nd * 8].reshape(nd, 8)[:, 7].astype(bool) != lo.reshape(nd, 8)[:, 7]).mean())
    s3, L3 = runs(lo)
    o['midnight'] = float(((s3 // 8) != ((s3 + L3 - 1) // 8)).sum() / yf)
    for k, nm in enumerate(('d3', 'd4', 'd5')):
        o[nm] = float(dead[k] / yf)
    return o


def disp(ms, cs):
    m, c = np.concatenate(ms), np.concatenate(cs).astype(float)
    bi = np.floor(m / .5).astype(int)
    v, w = 0., 0
    for u in np.unique(bi):
        k = bi == u
        if k.sum() > 1:
            v, w = v + c[k].var() * k.sum(), w + k.sum()
    return float(np.sqrt(v / max(w, 1)))


def row(R, real=False):
    rs = []
    for k, q in enumerate(R['rep']):
        mr = np.asarray(q['h'][3]['V'], float)
        m = mr if real else R['V3'][k]
        rs.append(met(m, mr, R['nL'][k], R['c3'][k] if not real else (mr < CALM), q, R['dead'][k] if not real else np.zeros(3)))
    o = {k: float(np.nanmean([r[k] for r in rs])) for k in rs[0] if not k.startswith('_')}
    o['disp12'] = disp([r['_m12'] for r in rs], [r['_c12'] for r in rs])
    o['disp6'] = disp([r['_m6'] for r in rs], [r['_c6'] for r in rs])
    return o


KEYS = [('p_mix12', 'P(mixed | 距离 1–2)'), ('mix1', 'mixed 距离≥1 /年'), ('conf12', '12h 打架/年'), ('disp12', 'c|m12 离散度'), ('disp6', 'c|m6 离散度'),
        ('sw', 'switch 对/年'), ('low12', '1–2 块 low 段/年'), ('high12', '1–2 块 high 段/年'), ('dmd50', 'down-sw Δm p50'), ('dm3', '|Δm|>3 /年'),
        ('dm_sd', 'Δm std'), ('thr', 'm3 在 4.47±0.3'), ('r12', '12h 内 std 比'), ('r24', '一天内 std 比'), ('day_abs', '每天 low 块误差 |·|'),
        ('day_exact', '每天恰好 = n_L'), ('mon_abs', '每月 low 块误差 |·|'), ('pat_last', '内部 pattern 末块 ≠ 实际'), ('midnight', '跨午夜 low 段/年'),
        ('d3', 'dead W3/年'), ('d4', 'dead W4/年'), ('d5', 'dead W5/年')]


def write(col, rows):
    json.dump(rows, open(f'{O}/trend_{col}.json', 'w'), indent=1)
    L = [f'# B20 趋势表：{col}（2019、2020 × {NS}，真实 daily mean + 真实 n_L → 3-h skeleton）', '',
         '| 行 | ' + ' | '.join(n for _, n in KEYS) + ' |', '|' + '---|' * (len(KEYS) + 1)]
    for nm, r in rows.items():
        L.append(f'| {nm} | ' + ' | '.join('–' if r.get(k) is None or (isinstance(r.get(k), float) and np.isnan(r[k])) else f'{r[k]:.3f}' for k, _ in KEYS) + ' |')
    open(f'{O}/trend_{col}.md', 'w').write('\n'.join(L) + '\n')


def main(col):
    os.makedirs(O, exist_ok=True)
    rows = json.load(open(f'{O}/trend_{col}.json')) if os.path.exists(f'{O}/trend_{col}.json') else {}
    base = f'{O}/trend_base.json'
    if 'S1' not in rows:
        if os.path.exists(base):
            rows.update(json.load(open(base)))
        else:
            R = skeleton(None, None)
            b = {'real': row(R, True), 'S1': row(R)}
            b['S1'].update(forced_fallback=R['nfb'], pattern_eq_nL=R['chk'])
            json.dump(b, open(base + f'.{os.getpid()}', 'w'), indent=1)
            os.replace(base + f'.{os.getpid()}', base)
            rows.update(b)
        write(col, rows)
        print(col, 'base rows', flush=True)
    while True:
        fs = sorted(glob.glob(f'{MD}/{col}@*.pt'), key=STEP)
        if SM:
            fs = fs[:1]
        todo = [f for f in fs if f'@{STEP(f)}' not in rows]
        for f in todo:
            st = STEP(f)
            t0 = time.time()
            ck = torch.load(f, map_location='cuda', weights_only=False)
            R = skeleton(col, ck)
            rows[f'@{st}'] = row(R)
            rows[f'@{st}'].update(forced_fallback=R['nfb'], csdead=R['csdead'], pattern_eq_nL=R['chk'])
            write(col, rows)
            print(col, f'@{st}', {k: round(v, 3) for k, v in rows[f'@{st}'].items() if isinstance(v, float)}, f'{time.time() - t0:.0f}s', flush=True)
        if os.path.exists(f'{MD}/{col}.json') and not todo:
            break
        time.sleep(60)
    print(col, 'trend done', flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
