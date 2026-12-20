"""B23 metrics (CPU). Definitions as B21 / B22 (b19_read.met, b19_o3q.extra's energies, b21_met.lulls, b22_ord's level variances); every
metric is stored as an absolute value per synthetic year and for the source year, relative ones are formed per sample afterwards.
python -m b1.b23_met rows        one json per finished generation file -> b1/out/b23/met/*.json (cached)
python -m b1.b23_met tab [OUT]   tables 3.1, 3.2 (+ csv), 3.4, process -> b1/out/b23/OUT (tables.md), yearly_rtail.csv, yearly_rm1.csv
"""
import csv
import glob
import json
import os
import sys

import numpy as np

from b1.b15_check import month_hod, years
from b1.b19_read import met
from b1.core import CALM
from b1.prep import OUT

O = f'{OUT}/b23'
TB, HI, ORD = 1.58498, 11.78, (6.74, 8.12)
GR = dict(train=list(range(2005, 2019)), hold=[2019, 2020], eval=list(range(2021, 2026)))
ALLY = list(range(2005, 2026))
GOF = {y: g for g, ys in GR.items() for y in ys}
OLD = {'S1_rtail_s0a': f'{OUT}/b16/gen/FULL_S1_s0_', 'F-eL_rtail_s0a': f'{OUT}/b22/gen/FULL_B22-F-eL-b1000_s0_',
       'C24s_rtail_s0a': f'{OUT}/b21/gen/FULL_B21-C24s-AR1000_s0_'}
# key, label, kind: a absolute, r relative to the source year, p process (no source value), e error (source value 0)
K = [('vmean', '年平均风速 (m/s)', 'a'), ('dstd', 'daily mean 的 std (m/s)', 'a'), ('calm', '年 calm 小时数', 'a'),
     ('mcal_mean', '月块 calm 误差绝对值的均值 (h)', 'e'), ('mcal_max', '月块 calm 误差绝对值的最大 (h)', 'e'), ('intra', '日内 std（对源年）', 'r'),
     ('n48', '≥ 48 h lull 个数/年', 'a'), ('longest', '每年最长 lull (h)', 'a'), ('c48', '≥ 48 h lull 的 calm 占比', 'a'),
     ('near1', '源年最长 lull 所在月 ±1 月内的最长 lull (h)', 'a'), ('near2', '同上 ±2 月 (h)', 'a'),
     ('sig', '1 h 变化 std（对源年）', 'r'), ('skew', '1 h 变化 skewness', 'a'), ('B+', '大步 涨/年', 'a'), ('B-', '大步 跌/年', 'a'),
     ('Xdn', '一步跌穿 4.47 /年', 'a'), ('Xup', '一步涨穿 4.47 /年', 'a'), ('l12', 'hourly lull 1–2 h /年', 'a'), ('l6', 'hourly lull ≤ 6 h /年', 'a'),
     ('e36', '3–6 h 能量（对源年）', 'r'), ('e3', '< 3 h 能量（对源年）', 'r'),
     ('hw12', '≥ 12 h 高于 11.78 的事件/年', 'a'), ('hwmax', '大风最长持续 (h)', 'a'),
     ('W3', 'W3 日内方差（对源年，全部天）', 'r'), ('W4', 'W4 日内方差（对源年，全部天）', 'r'), ('W5', 'W5 日内方差（对源年，全部天）', 'r'),
     ('oW3', 'W3 日内方差，有低块的普通天', 'd'), ('oW4', 'W4 日内方差，有低块的普通天', 'd'), ('oW5', 'W5 日内方差，有低块的普通天', 'd'),
     ('ghi', 'GHI 年总量（对源年）', 'r'), ('ghimax', 'GHI 最大值 (W/m²)', 'a'), ('ghicl', '超过 clear-sky 的小时数/年', 'a'),
     ('first_ok', '月块首次通过率', 'p'), ('tries', '平均尝试/块', 'p'), ('tmax', '最大尝试次数', 'p'), ('stuck', '50 次仍未过的月块/年', 'p'),
     ('dead', 'dead end /年', 'p'), ('sec', '每个合成年用时 (s)', 'p')]
KIND = {k: t for k, _, t in K}
NAME = {k: n for k, n, _ in K}


def runs(x):
    z = np.concatenate([[0], x.astype(int), [0]])
    d = np.diff(z)
    s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    return s, e - s


def wmonths(mon, m, w):
    return np.abs(mon - m) <= w                      # inside the calendar year, no wrap


def one(v, ghi, q, mlong=None):
    """v, ghi hourly of one year -> metrics (absolute)."""
    n = q['ndays'] * 24
    v, yf = np.asarray(v[:n], float), n / 8760
    mon, _ = month_hod(q)
    m = met(v, TB)
    o = {k: m[k] for k in ('sig', 'skew', 'B+', 'B-', 'Xdn', 'Xup')}
    x = v - v.mean()
    P, fr = np.abs(np.fft.rfft(x)) ** 2 / n ** 2, np.fft.rfftfreq(n, 1.)
    o['e36'], o['e3'] = P[(fr > 1 / 6) & (fr <= 1 / 3)].sum(), P[fr > 1 / 3].sum()
    D = v.reshape(-1, 24)
    dm = D.mean(1)
    o['vmean'], o['dstd'], o['intra'] = v.mean(), dm.std(), D.std(1).mean()
    low = v < CALM
    s, L = runs(low)
    o['calm'] = low.sum()
    o['n48'], o['longest'], o['c48'] = (L >= 48).sum() / yf, L.max(), L[L >= 48].sum() / low.sum()
    o['l12'], o['l6'] = (L <= 2).sum() / yf, (L <= 6).sum() / yf
    mid = mon[np.minimum(s + L // 2, n - 1)]
    if mlong is None:
        mlong = int(mid[L.argmax()])
        o['mlong'] = mlong
    for w in (1, 2):
        o[f'near{w}'] = L[wmonths(mid, mlong, w)].max(initial=0)
    _, Lw = runs(v > HI)
    o['hw12'], o['hwmax'] = (Lw >= 12).sum() / yf, Lw.max(initial=0)
    m3 = D.reshape(-1, 8, 3).mean(2)
    m6, m12 = m3.reshape(-1, 4, 2).mean(2), m3.reshape(-1, 2, 4).mean(2)
    W = dict(W3=m12.var(1), W4=m6.var(1) - m12.var(1), W5=m3.var(1) - m6.var(1))
    od = (dm >= ORD[0]) & (dm <= ORD[1]) & (m3 < CALM).any(1)
    o['on'] = int(od.sum())
    for k, a in W.items():
        o[k] = a.mean()
        o['o' + k] = a[od].sum()                       # sum over the days; divided by 'on' later
    if ghi is not None:
        g, cs = np.asarray(ghi[:n], float), np.asarray(q['cs'][:n], float)
        o['ghi'], o['ghimax'], o['ghicl'] = g.sum(), g.max(), (g > cs * (1 + 1e-4) + 1e-3).sum() / yf
    return {k: float(a) for k, a in o.items()}, mlong


def files(nm):
    if nm in OLD:
        return [f'{OLD[nm]}{g}' for g in ('hold', 'eval', 'train')]
    return [f'{O}/gen/{nm}']


def names():
    return sorted([os.path.basename(f)[:-5] for f in glob.glob(f'{O}/gen/*.json')] + list(OLD))


def rows():
    os.makedirs(f'{O}/met', exist_ok=True)
    _, Q = years()
    real, ml = {}, {}
    for y in ALLY:
        real[y], ml[y] = one(Q[y]['v'], Q[y]['ghi'], Q[y])
    json.dump(real, open(f'{O}/met/_real.json', 'w'))
    for nm in names():
        f_out = f'{O}/met/{nm}.json'
        if os.path.exists(f_out):
            continue
        R = []
        for f in files(nm):
            Z0, J = np.load(f + '.npz'), json.load(open(f + '.json'))
            Z = {k: Z0[k] for k in Z0.files if k in ('v', 'ghi', 'Cgen', 'Csrc', 'mdead_row', 'years') or k.startswith('L_')}
            sec = (J['sec_total'] if 'sec_total' in J else J['sec']['total']) / J['rows_batch']
            ns = len(Z['v']) // len(Z['years'])
            for i, y in enumerate(int(y) for y in Z['years']):
                for j in range(ns):
                    r = i * ns + j
                    o, _ = one(Z['v'][r], Z['ghi'][r] if 'ghi' in Z else None, Q[y], ml[y])
                    e = np.abs(Z['Cgen'][r].astype(float) - Z['Csrc'][r])
                    ok = np.asarray(Z['L_ok'][r], bool)
                    o.update(y=y, j=j, mcal_mean=float(e.mean()), mcal_max=float(e.max()), first_ok=float(np.mean(Z['L_first_ok'][r])),
                             tries=float(Z['L_tries'][r].mean()), tmax=int(Z['L_tries'][r].max()), stuck=int((~ok).sum()),
                             bad=[int(b) + 1 for b in np.where(~ok)[0]], tries_b=[int(t) for t in Z['L_tries'][r]],
                             dead=float(Z['mdead_row'][r].sum() / (Q[y]['ndays'] / 365)), sec=sec)
                    R.append(o)
        json.dump(R, open(f_out + '.tmp', 'w'))
        os.replace(f_out + '.tmp', f_out)
        print('rows', nm, len(R), flush=True)


# ------------------------------------------------------------------ tables
def get(nms):
    R = []
    for nm in nms:
        f = f'{O}/met/{nm}.json'
        if os.path.exists(f):
            R += json.load(open(f))
    return R


def val(X, k, real, ys):
    """mean of metric k over the samples X of the source years ys; relative metrics: mean of (gen / source - 1); d: ratio of day means - 1."""
    X = [o for o in X if o['y'] in ys]
    if not X or k not in X[0]:
        return np.nan
    t = KIND[k]
    if t == 'r':
        return np.mean([o[k] / real[o['y']][k] - 1 for o in X])
    if t == 'd':
        a, b = sum(o[k] for o in X) / max(sum(o['on'] for o in X), 1), sum(real[y][k] for y in ys) / max(sum(real[y]['on'] for y in ys), 1)
        return a / b - 1
    return np.max([o[k] for o in X]) if k == 'tmax' else np.mean([o[k] for o in X])


def fm(x, k, sg=False):
    if x is None or not np.isfinite(x):
        return '–'
    if KIND[k] in 'rd':
        return f'{100 * x:+.1f}%'
    a = abs(x)
    s = '+' if sg else ''
    return f'{x:{s}.3f}' if a < 10 else f'{x:{s}.1f}' if a < 1000 else f'{x:{s}.0f}'


def fs(x, k):
    return '–' if not np.isfinite(x) else f'{100 * x:.1f}pp' if KIND[k] in 'rd' else f'{x:.3f}' if x < 10 else f'{x:.1f}'


T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447}


def tab(out='tables.md'):
    real = {int(y): v for y, v in json.load(open(f'{O}/met/_real.json')).items()}
    rng = np.random.default_rng(0)
    have = lambda nm: os.path.exists(f'{O}/met/{nm}.json')
    A = lambda c, s: f'{c}_rtail_s{s}a'
    SEEDS = {'F-eL': [0, 1, 2, 3], 'F': [1, 2, 3], 'S1': [0, 1, 2, 3], 'C24s': [0, 1, 2, 3]}
    LB = {'F-eL': 'F-eL + A_r', 'F': 'F + A_r', 'S1': 'S1', 'C24s': 'C24s + A_r'}
    X = {(c, s): get([A(c, s)]) for c, ss in SEEDS.items() for s in ss if have(A(c, s))}
    TX = {c: get([f'{c}_rtail_s1a']) for c in ('T1', 'T2', 'U1', 'U2') if have(f'{c}_rtail_s1a')}
    rk = lambda k, ys: np.nan if KIND[k] in 'pe' else 0. if KIND[k] in 'rd' else np.mean([real[y][k] for y in ys])
    GRP = [('全部 21 年', ALLY), ('训练年 2005–2018', GR['train']), ('holdout 2019–2020', GR['hold']), ('评估年 2021–2025', GR['eval'])]
    L, J = ['# B23 表', '', '每个 seed 用前 8 个样本（和已有的 seed 0 可比）；"± sd" 是 seed 之间的样本标准差。带 % 的行是对源年份的相对差。', ''], {}
    L += ['## 3.1 seed 表', '']
    for gn, ys in GRP:
        sF = [s for s in SEEDS['F-eL'] if ('F-eL', s) in X]
        L += [f'### {gn}', '', '| 指标 | real | ' + ' | '.join(f'F-eL+A_r s{s}' for s in sF) + ' | F-eL + A_r | F + A_r | S1 | C24s + A_r | 51 样本（s1–3） |', '|' + '---|' * (7 + len(sF))]
        P51 = get([f'F-eL_rtail_s{s}{p}' for s in (1, 2, 3) for p in 'ab'])
        for k, nm, _ in K:
            row, st = [], {}
            for c, ss in SEEDS.items():
                u = np.array([val(X[c, s], k, real, ys) for s in ss if (c, s) in X])
                st[c] = u
                if c == 'F-eL':
                    row += [fm(x, k) for x in u]
            row += [f'{fm(u.mean(), k)} ± {fs(u.std(ddof=1), k) if len(u) > 1 else "–"}' if len(u) else '–' for u in st.values()]
            J[f'{gn}|{k}'] = {c: u.tolist() for c, u in st.items()}
            L.append(f'| {nm} | {"–" if KIND[k] in "rdpe" else fm(rk(k, ys), k)} | ' + ' | '.join(row) + f' | {fm(val(P51, k, real, ys), k)} |')
        L.append('')
    L += ['### F-eL + A_r 减其他列（全部 21 年，seed 均值之差；95% 区间：Welch t，把 seed 当重复；** 不含 0）', '',
          '| 指标 | − real | − S1 | − C24s + A_r | − F + A_r（同 seed 配对） |', '|---|---|---|---|---|']
    for k, nm, _ in K:
        u = J[f'全部 21 年|{k}']
        a, row = np.array(u['F-eL']), []

        def ci(d, se, df):
            if not np.isfinite(d) or not np.isfinite(se):
                return '–'
            h = T975[min(max(int(df), 1), 6)] * se
            return ('**' if abs(d) > h else '') + fm(d, k, True) + ('**' if abs(d) > h else '') + f' ± {fs(h, k)}'
        n = len(a)
        row.append('–' if KIND[k] in 'pe' or n < 2 else ci(a.mean() - rk(k, ALLY), a.std(ddof=1) / n ** .5, n - 1))
        for c in ('S1', 'C24s'):
            b = np.array(u[c])
            if len(b) < 2 or n < 2:
                row.append('–')
                continue
            va, vb = a.var(ddof=1) / n, b.var(ddof=1) / len(b)
            df = (va + vb) ** 2 / max(va ** 2 / (n - 1) + vb ** 2 / (len(b) - 1), 1e-300)
            row.append(ci(a.mean() - b.mean(), (va + vb) ** .5, df))
        ps = [s for s in (1, 2, 3) if ('F', s) in X and ('F-eL', s) in X]
        d = np.array([val(X['F-eL', s], k, real, ALLY) - val(X['F', s], k, real, ALLY) for s in ps])
        row.append(ci(d.mean(), d.std(ddof=1) / len(d) ** .5, len(d) - 1) if len(d) > 1 else '–')
        L.append(f'| {nm} | ' + ' | '.join(row) + ' |')
    L += ['', '## 2.4 训练 seed（采样 seed 1，21 × 8；T = F 和 A_r 线重训，U = 上层 + state 层换 B15 的训练 seed）', '',
          '| 指标 | 原 checkpoint | T1 | T2 | U1 | U2 | sd（原、T1、T2） | sd（原、U1、U2） | 采样 seed 之间 sd（s0–3） |', '|' + '---|' * 9]
    b0 = X.get(('F-eL', 1), [])
    for k, nm, _ in K:
        u = {c: val(x, k, real, ALLY) for c, x in [('0', b0)] + [(c, TX.get(c, [])) for c in ('T1', 'T2', 'U1', 'U2')]}
        sd = lambda cs: fs(np.std([u[c] for c in cs], ddof=1), k)
        a = np.array(J[f'全部 21 年|{k}']['F-eL'])
        L.append(f'| {nm} | ' + ' | '.join(fm(x, k) for x in u.values()) + f' | {sd(["0", "T1", "T2"])} | {sd(["0", "U1", "U2"])} | {fs(a.std(ddof=1), k) if len(a) > 1 else "–"} |')
    # ---- 3.2
    for rule in ('rtail', 'rm1'):
        S = get([f'F-eL_{rule}_s{s}{p}' for s in (1, 2, 3) for p in 'ab'])
        if not S:
            continue
        C = []
        L += ['', f'## 3.2 逐年表，F-eL + A_r，{"R-tail" if rule == "rtail" else "R-m1"} 规则（每年 {len(S) // 21} 个样本）', '',
              '分位 = 真实值在样本里的位置（0–1，并列算一半）；"外" = 在全部样本之外。', '']
        SUM = []
        for k, nm, t in K:
            if k in ('sec',):
                continue
            L += [f'### {nm}', '', '| 年 | 组 | 源年份 | 均值 | p10 | p50 | p90 | 分位 |', '|---|---|---|---|---|---|---|---|']
            qs = {}
            for y in ALLY:
                o = [a for a in S if a['y'] == y]
                if t == 'd':
                    x = np.array([a[k] / a['on'] for a in o if a['on']])
                    r = real[y][k] / real[y]['on'] if real[y]['on'] else np.nan
                else:
                    x = np.array([a[k] for a in o], float)
                    r = np.nan if t in 'pe' else real[y][k]
                if not len(x):
                    continue
                q = np.nan if not np.isfinite(r) else ((x < r - 1e-9).sum() + .5 * (np.abs(x - r) <= 1e-9).sum()) / len(x)
                out_ = np.isfinite(r) and (r < x.min() - 1e-9 or r > x.max() + 1e-9)
                qs[y] = q
                p = np.percentile(x, [10, 50, 90])
                f = (lambda z: '–' if not np.isfinite(z) else f'{z:.3g}' if abs(z) < 1 else f'{z:.2f}' if abs(z) < 100 else f'{z:.0f}')
                L.append(f'| {y} | {GOF[y]} | {f(r)} | {f(x.mean())} | ' + ' | '.join(f(z) for z in p) + f' | {"–" if not np.isfinite(q) else f"{q:.2f}"}{" 外" if out_ else ""} |')
                C.append(dict(rule=rule, year=y, group=GOF[y], metric=k, label=nm, source=r, mean=x.mean(), p10=p[0], p50=p[1], p90=p[2], min=x.min(), max=x.max(),
                              quantile=q, outside=int(out_), n=len(x)))
            if t not in 'pe':
                def cnt(ys):
                    z = np.array([qs[y] for y in ys if y in qs and np.isfinite(qs[y])])
                    return [int(((z >= a) & (z < b)).sum()) for a, b in ((-1, .05), (.05, .25), (.25, .75), (.75, .95 + 1e-12), (.95 + 1e-12, 2))]
                a, b = cnt(GR['train']), cnt(GR['hold'] + GR['eval'])
                no = [str(c['year']) for c in C if c['metric'] == k and c['outside']]
                L += ['', f'分位分布（<0.05 / 0.05–0.25 / 0.25–0.75 / 0.75–0.95 / >0.95）：训练年 {" / ".join(map(str, a))}，非训练年 {" / ".join(map(str, b))}']
                SUM.append((nm, a, b, no))
            L.append('')
        L += [f'### 分位汇总（{rule}）', '', '| 指标 | 训练年 14：<.05 / –.25 / –.75 / –.95 / >.95 | 非训练年 7 | 在全部样本之外的年 |', '|---|---|---|---|']
        L += [f'| {n} | {" / ".join(map(str, a))} | {" / ".join(map(str, b))} | {", ".join(z) or "–"} |' for n, a, b, z in SUM]
        with open(f'{O}/yearly_{rule}.csv', 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(C[0]))
            w.writeheader(), w.writerows(C)
        # ---- 3.4
        L += ['', f'## 3.4 生成 − 真实，训练年 / holdout / 评估年（{rule}；按源年份 bootstrap 95% 区间；holdout 只有 2 年，区间没有意义，只作参考）', '',
              '| 指标 | 训练年 | holdout | 评估年 | 非训练年（7） | 非训练 − 训练 | 区间不重叠的组 |', '|' + '---|' * 7]
        for k, nm, t in K:
            if t in 'p' and k not in ('first_ok', 'tries', 'stuck', 'dead'):
                continue
            by = {}
            for y in ALLY:
                o = [a for a in S if a['y'] == y]
                if t == 'd':
                    if not real[y]['on']:
                        continue
                    by[y] = np.array([sum(a[k] for a in o) / max(sum(a['on'] for a in o), 1), real[y][k] / real[y]['on'], real[y]['on']])
                else:
                    by[y] = val(o, k, real, [y]) - (real[y][k] if t == 'a' else 0)

            def stat(ys):
                z = [by[y] for y in ys]
                if t == 'd':
                    z = np.array(z)
                    return (z[:, 0] * z[:, 2]).sum() / (z[:, 1] * z[:, 2]).sum() - 1
                return np.mean(z)
            G4 = {g: [y for y in ys if y in by] for g, ys in list(GR.items()) + [('non', GR['hold'] + GR['eval'])]}
            B = {g: np.array([stat(rng.choice(ys, len(ys))) for _ in range(2000)]) for g, ys in G4.items()}
            c_ = {g: np.percentile(b, [2.5, 97.5]) for g, b in B.items()}
            dd = np.percentile(B['non'] - B['train'], [2.5, 97.5])
            f2 = lambda m, c: f'{fm(m, k, True)} ({fm(c[0], k, True)}..{fm(c[1], k, True)})'
            no = [f'{a}/{b}' for a, b in (('train', 'hold'), ('train', 'eval'), ('train', 'non')) if c_[a][0] > c_[b][1] or c_[a][1] < c_[b][0]]
            L.append(f'| {nm} | ' + ' | '.join(f2(stat(G4[g]), c_[g]) for g in G4) + f' | {"**" if dd[0] > 0 or dd[1] < 0 else ""}{f2(stat(G4["non"]) - stat(G4["train"]), dd)} | {", ".join(no) or "–"} |')
        # ---- stuck blocks
        L += ['', f'## 卡住的月块（{rule}：50 次仍未过；R-tail / R-m1 都没有 fallback，留误差最小的一次）', '']
        st = {}
        for a in S:
            for b in a['bad']:
                st[a['y'], b] = st.get((a['y'], b), 0) + 1
        n1 = len(S) // 21
        tb = np.array([a['tries_b'] for a in S])
        L += [f'合计 {sum(st.values())} / {len(S) * 12} 块，{len({1 for a in S if a["bad"]}) and sum(bool(a["bad"]) for a in S)} / {len(S)} 个合成年至少有一块没过；平均尝试/块 {tb.mean():.2f}，最大 {tb.max()}。', '',
              '年-月块（未过样本数 / ' + str(n1) + '）：' + ('，'.join(f'{y}-{b}（{c}）' for (y, b), c in sorted(st.items(), key=lambda z: -z[1])) or '无')]
    open(f'{O}/{out}', 'w').write('\n'.join(L) + '\n')
    json.dump(J, open(f'{O}/tables.json', 'w'))
    i = next((i for i, l in enumerate(L) if l.startswith('## 3.2')), len(L))
    print('\n'.join(L[:i]))


if __name__ == '__main__':
    if sys.argv[1] == 'rows':
        rows()
        if len(sys.argv) > 2:
            tab()
    else:
        tab(*sys.argv[2:])
