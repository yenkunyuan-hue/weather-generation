"""B19 section 1.2 (CPU, no training, no new samples): readings of existing samples, every synthetic year vs its own source year.
python -m b1.b19_read   -> b1/out/b19/read.md, read.json
column groups 1-5 of the B19 task: sigma / m3 / skewness of 1-h changes; big steps by position and sign; Delta m; J on Delta m slopes;
mean-preserving line decomposition f = I(m, 3), r = v - f."""
import glob
import json
import os

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from b1.b15_check import years
from b1.core import CALM
from b1.prep import OUT

O = f'{OUT}/b19'
GR = dict(train=list(range(2005, 2019)), hold=[2019, 2020], eval=list(range(2021, 2026)))
GN = dict(all='全部 21 个来源年', train='训练年 2005–2018', hold='holdout 2019–2020', eval='评估年 2021–2025')


def interp_means(x, K, kind='cubic'):
    t = np.arange(len(x) + 1) * K
    S = np.concatenate([[0.0], np.cumsum(x) * K])
    F = CubicSpline(t, S) if kind == 'cubic' else PchipInterpolator(t, S)
    return np.diff(F(np.arange(len(x) * K + 1)))


def ev(a, b):
    """share of var(a) explained by b."""
    return 1 - np.var(a - b) / np.var(a) if len(a) > 1 and np.var(a) > 0 else np.nan


def met(v, T):
    v = np.asarray(v, float)
    n = len(v) // 6 * 6
    v = v[:n]
    yf = n / 8760
    m = v.reshape(-1, 3).mean(1)
    hi = m >= CALM
    dv = np.diff(v)
    t = np.arange(n - 1)
    bnd = (t + 1) % 3 == 0
    k = t // 3
    kk = np.minimum(k + 1, len(m) - 1)
    down = bnd & hi[k] & ~hi[kk]
    up = bnd & ~hi[k] & hi[kk]
    nsw = bnd & ~down & ~up
    inn = ~bnd
    R = {}
    s = dv.std()
    R['sig'], R['m3'] = s, (dv ** 3).mean()
    R['skew'] = R['m3'] / s ** 3
    for nm, msk in (('dn', down), ('up', up), ('nsw', nsw), ('in', inn)):
        R[f'B+_{nm}'] = ((dv > T) & msk).sum() / yf
        R[f'B-_{nm}'] = ((dv < -T) & msk).sum() / yf
    R['B+'] = (dv > T).sum() / yf
    R['B-'] = (dv < -T).sum() / yf
    R['Xdn'] = ((dv < -T) & (v[:-1] >= CALM) & (v[1:] < CALM)).sum() / yf
    R['Xup'] = ((dv > T) & (v[:-1] < CALM) & (v[1:] >= CALM)).sum() / yf
    dm = np.diff(m)
    J = dv[bnd]
    hb = hi[:-1]
    dsw, usw = hb & ~hi[1:], ~hb & hi[1:]
    R['dm_sd'] = dm.std()
    R['dm_sk'] = ((dm - dm.mean()) ** 3).mean() / dm.std() ** 3
    for c in (2, 3, 4):
        R[f'dm>{c}'] = (dm > c).sum() / yf
        R[f'dm<-{c}'] = (dm < -c).sum() / yf
    R['dmd50'] = np.median(dm[dsw]) if dsw.any() else np.nan
    R['dmd10'] = np.percentile(dm[dsw], 10) if dsw.any() else np.nan
    R['dmu50'] = np.median(dm[usw]) if usw.any() else np.nan
    R['dmu90'] = np.percentile(dm[usw], 90) if usw.any() else np.nan
    R['nsw'] = (dsw.sum() + usw.sum()) / yf
    R['Jd50'] = np.median(J[dsw]) if dsw.any() else np.nan
    R['JQd50'] = np.median(J[dsw] / dm[dsw]) if dsw.any() else np.nan
    sl = lambda mk: (J[mk] * dm[mk]).sum() / max((dm[mk] ** 2).sum(), 1e-12)
    R['sl_all'], R['sl_2'], R['sl_dn'], R['sl_up'] = sl(np.ones_like(dsw)), sl(np.abs(dm) > 2), sl(dsw), sl(usw)
    for kind, tag in (('cubic', ''), ('pchip', 'p')):
        f = interp_means(m, 3, kind)
        r = v - f
        df, dr = np.diff(f), np.diff(r)
        R[f'{tag}fB+'] = (df > T).sum() / yf
        R[f'{tag}fB-'] = (df < -T).sum() / yf
        R[f'{tag}r_bnd'] = dr[bnd].std()
        R[f'{tag}r_in'] = dr[inn].std()
        R[f'{tag}evJ'] = ev(J, df[bnd])
        R[f'{tag}ev1'] = ev(dv, df)
        R[f'{tag}fmin'] = f.min()
        R[f'{tag}fneg'] = (f < 0).mean()
        m6 = v.reshape(-1, 6).mean(1)
        c = interp_means(m6, 2, kind)
        R[f'{tag}ev6'] = ev(m[1::2] - m[::2], c[1::2] - c[::2])
    return {a: float(b) for a, b in R.items()}


G1 = [('sig', 'σ（1 h 变化 std）'), ('m3', 'm3 = E[dv³]'), ('skew', 'skewness')]
G2 = [('B+', '大步 涨 / 年（全部）'), ('B-', '大步 跌 / 年（全部）'),
      ('B+_dn', '涨 @ down-switch boundary'), ('B-_dn', '跌 @ down-switch boundary'), ('B+_up', '涨 @ up-switch boundary'), ('B-_up', '跌 @ up-switch boundary'),
      ('B+_nsw', '涨 @ 不切换 boundary'), ('B-_nsw', '跌 @ 不切换 boundary'), ('B+_in', '涨 @ 块内部'), ('B-_in', '跌 @ 块内部'),
      ('Xdn', '一步跌穿 4.47 的大步'), ('Xup', '一步涨穿 4.47 的大步')]
G3 = [('dm_sd', 'Δm std'), ('dm_sk', 'Δm skewness'), ('dm>2', 'Δm > 2'), ('dm<-2', 'Δm < −2'), ('dm>3', 'Δm > 3'), ('dm<-3', 'Δm < −3'),
      ('dm>4', 'Δm > 4'), ('dm<-4', 'Δm < −4'), ('dmd50', 'down-switch Δm p50'), ('dmd10', 'down-switch Δm p10'), ('dmu50', 'up-switch Δm p50'),
      ('dmu90', 'up-switch Δm p90'), ('nsw', 'switch 对 / 年'), ('Jd50', 'down-switch J p50'), ('JQd50', 'down-switch J/Δm p50')]
G4 = [('sl_all', 'J~Δm 斜率：全部 boundary'), ('sl_2', '斜率：|Δm| > 2'), ('sl_dn', '斜率：down-switch'), ('sl_up', '斜率：up-switch')]
G5 = [('fB+', 'f 单独产生的大步 涨 / 年'), ('fB-', 'f 单独产生的大步 跌 / 年'), ('r_bnd', 'r 的 1 h 变化 std @ boundary'), ('r_in', 'r 的 1 h 变化 std @ 块内部'),
      ('evJ', 'f 解释的 J 方差'), ('ev1', 'f 解释的全部 1 h 变化方差'), ('ev6', '6h→3h：I(m6,2) 解释的 split 方差'), ('fmin', 'f 最小值'), ('fneg', 'f < 0 的比例'),
      ('pfB+', '[pchip] f 大步 涨'), ('pfB-', '[pchip] f 大步 跌'), ('pevJ', '[pchip] 解释 J 方差'), ('pev1', '[pchip] 解释全部 1 h 方差'), ('pev6', '[pchip] 解释 split 方差'),
      ('pfmin', '[pchip] f 最小值')]
GROUPS = [('列组 1：σ、m3、skewness', G1), ('列组 2：大步（|dv| > T）次数 / 年', G2), ('列组 3：Δm', G3), ('列组 4：画法', G4), ('列组 5：连线分解（cubic；末尾几行 pchip）', G5)]
NOREL = {'skew', 'dm_sk', 'sl_all', 'sl_2', 'sl_dn', 'sl_up', 'evJ', 'ev1', 'ev6', 'pevJ', 'pev1', 'pev6', 'fmin', 'fneg', 'pfmin', 'm3', 'dmd50', 'dmd10', 'dmu50', 'dmu90', 'Jd50', 'JQd50'}

B16, B17, B18 = f'{OUT}/b16/gen', f'{OUT}/b17/gen', f'{OUT}/b18/gen'
SETS = [('真实 3-h 均值 + 现有 DF3', [f'{OUT}/b13/gen/O3_K_K_s0_{g}.npz' for g in GR]), ('O-1d（S1）', [f'{B16}/O1_S1.npz']),
        ('s0-A', [f'{B16}/FULL_s0-A_s0_{g}.npz' for g in GR]), ('S1', [f'{B16}/FULL_S1_s0_{g}.npz' for g in GR]),
        ('R-m1', [f'{B18}/FULL_R-m1_s0_{g}.npz' for g in GR]), ('X2-1', [f'{B17}/FULL_X2-1_s0_{g}.npz' for g in GR]),
        ('X3-1', [f'{B17}/FULL_X3-1_s0_{g}.npz' for g in GR]), ('S4', [f'{B16}/FULL_S4_s0_{g}.npz' for g in GR])] + \
       [(c, [f'{B18}/FULL_{c}_s0_{g}.npz' for g in GR]) for c in ('V-W-0.3', 'V-W-1', 'V-D', 'V-WD', 'V-G')]


def load_set(files, Q):
    by = {}
    for f in files:
        if not os.path.exists(f):
            print('missing', f, flush=True)
            continue
        Z = np.load(f)
        ys = [int(y) for y in Z['years']]
        V = Z['v']
        ns = len(V) // len(ys)
        for i, y in enumerate(ys):
            n = Q[y]['ndays'] * 24
            by.setdefault(y, []).extend(V[i * ns + j, :n].astype(float) for j in range(ns))
    return by


def main():
    os.makedirs(O, exist_ok=True)
    D, Q = years()
    real = {y: np.asarray(q['v'][:q['ndays'] * 24], float) for y, q in Q.items()}
    T = 3 * np.concatenate([np.diff(real[y]) for y in GR['train']]).std()
    print('T', T, flush=True)
    RR = {y: met(v, T) for y, v in real.items()}
    G = {}
    for nm, fs in SETS:
        by = load_set(fs, Q)
        if by:
            G[nm] = {y: [met(v, T) for v in X] for y, X in by.items()}
            print(nm, len(by), sum(len(x) for x in by.values()), flush=True)
    ex = sorted(glob.glob(f'{OUT}/b18/export/R-m1/2024/*.csv'))
    if ex:
        G['R-m1 导出 2024（50 个）'] = {2024: [met(np.loadtxt(f, delimiter=',', skiprows=1, usecols=1), T) for f in ex]}
    cs = list(G)
    ys = sorted(RR)
    json.dump(dict(T=T, real={str(y): RR[y] for y in ys}, gen={c: {str(y): G[c][y] for y in G[c]} for c in cs}), open(f'{O}/read.json', 'w'))
    f = lambda a: '' if a is None or not np.isfinite(a) else (f'{a:.3g}' if abs(a) < 1000 else f'{a:.0f}')
    T_ = ['# B19 1.2 已有样本的读数（不训练、不新生成）', '',
          f'大步阈值 T = 3 × 训练年真实 1 h 变化 std = **{T:.4f}** m/s。每个合成年只和自己的来源年比；"真实"列是对应来源年的真实值均值。',
          '格内：生成均值（相对真实的比值，只对计数 / std 类给出）。O-1d 只有 2019–2025；"R-m1 导出 2024" 只有 2024。', '']

    def cell(c, k, yk):
        yk = [y for y in yk if y in G[c]]
        if not yk:
            return ''
        g = np.nanmean([np.nanmean([x[k] for x in G[c][y]]) for y in yk])
        r = np.nanmean([RR[y][k] for y in yk])
        return f(g) if k in NOREL or not r else f'{f(g)} ({g / r:.2f}×)'

    for gk in ('all', 'train', 'hold', 'eval'):
        yk = ys if gk == 'all' else GR[gk]
        T_ += [f'## {GN[gk]}', '']
        for gname, L in GROUPS:
            T_ += [f'### {gname}', '', '| 指标 | 真实 | ' + ' | '.join(cs) + ' |', '|' + '---|' * (len(cs) + 2)]
            for k, nm in L:
                T_.append(f'| {nm} | {f(np.nanmean([RR[y][k] for y in yk]))} | ' + ' | '.join(cell(c, k, yk) for c in cs) + ' |')
            T_.append('')
    T_ += ['## 只看 2024（核对任务文档里的数）', '', '| 指标 | 真实 2024 | ' + ' | '.join(c for c in cs if 2024 in G[c]) + ' |', '|' + '---|' * (len([c for c in cs if 2024 in G[c]]) + 2)]
    for k, nm in G1 + G2[:2] + G2[2:10] + [('dmd50', 'down-switch Δm p50'), ('JQd50', 'down-switch J/Δm p50'), ('Jd50', 'down-switch J p50')]:
        T_.append(f'| {nm} | {f(RR[2024][k])} | ' + ' | '.join(cell(c, k, [2024]) for c in cs if 2024 in G[c]) + ' |')
    KY = [('sig', 'σ'), ('skew', 'skewness'), ('B-', '跌的大步'), ('B-_dn', '跌 @ down-switch'), ('dmd50', 'down-switch Δm p50'), ('JQd50', 'down-switch J/Δm p50'), ('sl_all', 'J~Δm 斜率'), ('evJ', 'f 解释 J 方差')]
    for k, nm in KY:
        T_ += ['', f'## 逐年：{nm}（真实 / 各列 8 样本均值）', '', '| 年 | 真实 | ' + ' | '.join(cs) + ' |', '|' + '---|' * (len(cs) + 2)]
        for y in ys:
            T_.append(f'| {y} | {f(RR[y][k])} | ' + ' | '.join(f(np.nanmean([x[k] for x in G[c][y]])) if y in G[c] else '' for c in cs) + ' |')
    # pooled check on real data (the task's 89 / 78 / 56 %)
    pool = {}
    for kind, tag in (('cubic', ''), ('pchip', 'p')):
        Js, Jf, ds, dfs, sp, spf = [], [], [], [], [], []
        for y in ys:
            v = real[y][:len(real[y]) // 6 * 6]
            m = v.reshape(-1, 3).mean(1)
            fl = interp_means(m, 3, kind)
            dv, df = np.diff(v), np.diff(fl)
            b = (np.arange(len(dv)) + 1) % 3 == 0
            Js.append(dv[b]), Jf.append(df[b]), ds.append(dv), dfs.append(df)
            c = interp_means(v.reshape(-1, 6).mean(1), 2, kind)
            sp.append(m[1::2] - m[::2]), spf.append(c[1::2] - c[::2])
        pool[kind] = dict(J=ev(np.concatenate(Js), np.concatenate(Jf)), all=ev(np.concatenate(ds), np.concatenate(dfs)), split=ev(np.concatenate(sp), np.concatenate(spf)))
    T_ += ['', '## 核对：真实 2005–2025 合并计算的连线解释比例', '', '| | J 方差 | 全部 1 h 变化方差 | 6h→3h split |', '|---|---|---|---|']
    for kind in pool:
        T_.append(f"| {kind} | {100 * pool[kind]['J']:.1f}% | {100 * pool[kind]['all']:.1f}% | {100 * pool[kind]['split']:.1f}% |")
    T_ += ['', '数值例子核对：', f'- cubic K=3：{np.round(interp_means(np.array([8.0, 7.0, 4.0, 3.5, 6.5, 9.0]), 3), 2).tolist()}',
           f'- cubic K=2：{np.round(interp_means(np.array([8.0, 5.0, 4.0, 7.0]), 2), 2).tolist()}']
    open(f'{O}/read.md', 'w').write('\n'.join(T_) + '\n')
    print('\n'.join(T_[-8:]))


if __name__ == '__main__':
    main()
