"""B23 3.3 diversity (CPU). Anomaly = hourly wind minus the training years' month x hour climatology (b22_div's definition).
Per source year: syn-syn correlation of block means over 1 h .. 30 d, within one sampling seed and between seeds; syn-real with the own source
year and with every other real year; nearest neighbours (non-overlapping 24 h / 6 d windows, every 2nd, raw hourly wind, reference windows with
a 6-h stride) to the source year, to each single other real year (median over them: same number of reference windows) and to the training years
(source excluded); start day of the longest lull; Jaccard overlap of the 3-h low blocks.
python -m b1.b23_div part NAME    NAME rtail | rm1 (F-eL + A_r, seeds 1-3, a + b) | S1 | F-eLa (seeds 0-3, 8 each)   -> b1/out/b23/div_NAME.json
python -m b1.b23_div tab          -> b1/out/b23/div.md, div.csv"""
import csv
import json
import os
import sys

import numpy as np

from b1.b15_check import climatology, month_hod, years
from b1.b22_div import nn, windows
from b1.b23_met import ALLY, GR, O, files, runs
from b1.core import CALM

AGG = {'1 h': 1, '1 d': 24, '3 d': 72, '6 d': 144, '12 d': 288, '30 d': 720}
SETS = {'rtail': [(s, f'F-eL_rtail_s{s}{p}') for s in (1, 2, 3) for p in 'ab'], 'rm1': [(s, f'F-eL_rm1_s{s}{p}') for s in (1, 2, 3) for p in 'ab'],
        'S1': [(s, f'S1_rtail_s{s}a') for s in (0, 1, 2, 3)], 'F-eLa': [(s, f'F-eL_rtail_s{s}a') for s in (0, 1, 2, 3)]}


def blk(x, k):
    n = x.shape[-1] // k * k
    return x[..., :n].reshape(*x.shape[:-1], -1, k).mean(-1)


def std(x):
    x = x - x.mean(-1, keepdims=True)
    return x / np.sqrt((x ** 2).sum(-1, keepdims=True) + 1e-12)


def part(name):
    D, Q = years()
    C = climatology(D)
    raw, an = {}, {}
    for y in ALLY:
        n = Q[y]['ndays'] * 24
        m, h = month_hod(Q[y])
        raw[y] = np.asarray(Q[y]['v'][:n], float)
        an[y] = raw[y] - C[m[:n], h[:n]]
    RW = {(w, y): windows(raw[y], w, 6).astype(np.float32) for w in (24, 144) for y in ALLY}
    V, S = {y: [] for y in ALLY}, {y: [] for y in ALLY}
    miss = []
    for s, nm in SETS[name]:
        for f in files(nm):
            if not os.path.exists(f + '.npz'):
                miss.append(nm)
                continue
            Z = np.load(f + '.npz')
            v, ys = Z['v'], [int(y) for y in Z['years']]
            ns = len(v) // len(ys)
            for i, y in enumerate(ys):
                V[y].append(v[i * ns:(i + 1) * ns, :Q[y]['ndays'] * 24].astype(float)), S[y].extend([s] * ns)
    R = {}
    for y in ALLY:
        v, sd = np.concatenate(V[y]), np.array(S[y])
        n, N = v.shape[1], len(v)
        m, h = month_hod(Q[y])
        a = v - C[m[:n], h[:n]]
        iu = np.triu_indices(N, 1)
        same = sd[iu[0]] == sd[iu[1]]
        o = dict(n=N)

        def pair(M, k):
            x = M[iu]
            o[k], o[k + '|in'], o[k + '|out'] = float(x.mean()), float(x[same].mean()), float(x[~same].mean())
        for nm, k in AGG.items():
            B = std(blk(a, k))
            pair(B @ B.T, f'ss {nm}')
            o[f'sr {nm}'] = float((B @ std(blk(an[y], k))).mean())
            q = []
            for z in ALLY:
                if z != y:
                    r = blk(an[z], k)
                    e = min(len(r), B.shape[1])
                    q.append((std(blk(a, k)[:, :e]) @ std(r[:e])).mean())
            o[f'so {nm}'] = float(np.mean(q))
        for w in (24, 144):
            X = np.concatenate([windows(x, w, w)[::2] for x in v]).astype(np.float32)
            real = windows(raw[y], w, w)[::2].astype(np.float32)
            d = {z: nn(X, RW[w, z]) for z in ALLY}
            dr = {z: nn(real, RW[w, z]) for z in ALLY if z != y}
            tr = [z for z in GR['train'] if z != y]
            o[f'nn{w} src'] = float(np.median(d[y]))
            o[f'nn{w} oth'] = float(np.median([np.median(d[z]) for z in ALLY if z != y]))
            o[f'nn{w} real1'] = float(np.median([np.median(dr[z]) for z in dr]))
            o[f'nn{w} tr'] = float(np.median(np.min([d[z] for z in tr], 0)))
            o[f'nn{w} realtr'] = float(np.median(np.min([dr[z] for z in tr], 0)))
            o[f'nn{w} closer'] = float(np.mean(d[y] <= np.min([d[z] for z in ALLY], 0) + 1e-6))        # nearest of the 21 years is the source (chance ~ 1/21)
        st = []
        for x in v:
            s_, L_ = runs(x < CALM)
            st.append(s_[L_.argmax()] / 24.)
        g = lambda x: float(np.sqrt(-2 * np.log(max(np.abs(np.exp(2j * np.pi * np.asarray(x) / 365.).mean()), 1e-9))) * 365 / (2 * np.pi))
        o['lpos'] = g(st)
        o['lpos|in'] = float(np.mean([g(np.array(st)[sd == s]) for s in sorted(set(sd))]))
        lo = (v.reshape(N, -1, 3).mean(-1) < CALM).astype(np.float32)
        I = lo @ lo.T
        c = lo.sum(1)
        pair(I / (c[:, None] + c[None] - I), 'jac')
        lr = (raw[y].reshape(-1, 3).mean(1) < CALM).astype(np.float32)
        o['jac src'] = float(((lo @ lr) / (c + lr.sum() - lo @ lr)).mean())
        R[y] = o
        print(name, y, {k: round(z, 3) for k, z in o.items() if k in ('n', 'ss 6 d', 'sr 6 d', 'nn24 src', 'nn24 oth', 'lpos')}, flush=True)
    json.dump(dict(rows=R, missing=miss), open(f'{O}/div_{name}.json', 'w'), indent=1)


def tab():
    D = {n: json.load(open(f'{O}/div_{n}.json'))['rows'] for n in SETS if os.path.exists(f'{O}/div_{n}.json')}
    LB = {'rtail': 'F-eL + A_r，R-tail（51）', 'rm1': 'F-eL + A_r，R-m1（51）', 'S1': 'S1（s0–3 × 8）', 'F-eLa': 'F-eL + A_r，R-tail（s0–3 × 8）'}
    L = ['# B23 3.3 多样性', '', '距平 = 减去训练年的"月 × 小时"气候态。参照（R-m1 2024，50 样本）syn–syn：1 h 0.03 / 1 d 0.04 / 3 d 0.07 / 6 d 0.11 / 12 d 0.19 / 30 d 0.95。',
         'NN 的"其他单年"= 到其余 20 个真实年各自的最近邻取中位数，参照窗口数和源年份相同，可直接比。', '']
    g0 = [('全部', ALLY), ('训练年', GR['train']), ('非训练年', GR['hold'] + GR['eval'])]
    KS = [f'{p} {a}{x}' for p, xs in (('ss', ('', '|in', '|out')), ('sr', ('',)), ('so', ('',))) for x in xs for a in AGG] + \
         [f'nn{w} {k}' for w in (24, 144) for k in ('src', 'oth', 'real1', 'tr', 'realtr', 'closer')] + ['lpos', 'lpos|in', 'jac', 'jac|in', 'jac|out', 'jac src']
    NM = {'ss': 'syn–syn', 'sr': 'syn–源年', 'so': 'syn–其他真实年', 'nn24': 'NN 24 h', 'nn144': 'NN 6 d', 'lpos': '最长 lull 起始日圆周 sd（天）', 'jac': '3-h low 块 Jaccard'}
    SX = {'src': '→ 源年', 'oth': '→ 其他单年', 'real1': '真实年 → 其他单年', 'tr': '→ 训练年（除源年）', 'realtr': '真实年 → 训练年（除自己）', 'closer': '最近的一年就是源年的比例（随机 0.048）'}

    def lab(k):
        a, _, x = k.partition('|')
        h, _, t = a.partition(' ')
        return f'{NM[h]} {SX.get(t, t)}{dict([("in", "（同 seed）"), ("out", "（跨 seed）")]).get(x, "")}'
    L += ['| 量 | ' + ' | '.join(f'{LB[n]} {g}' for n in D for g, _ in g0) + ' |', '|' + '---|' * (1 + 3 * len(D))]
    for k in KS:
        L.append(f'| {lab(k)} | ' + ' | '.join(f'{np.mean([D[n][str(y)][k] for y in ys]):.3f}' for n in D for _, ys in g0) + ' |')
    for n in D:
        ks = ['ss 1 h', 'ss 1 d', 'ss 3 d', 'ss 6 d', 'ss 12 d', 'ss 30 d', 'sr 1 d', 'sr 6 d', 'so 6 d', 'nn24 src', 'nn24 oth', 'nn144 src', 'nn144 oth', 'lpos', 'jac', 'jac src']
        L += ['', f'## 逐年：{LB[n]}', '', '| 年 | ' + ' | '.join(lab(k) for k in ks) + ' |', '|' + '---|' * (1 + len(ks))]
        L += [f'| {y} | ' + ' | '.join(f'{D[n][str(y)][k]:.3f}' for k in ks) + ' |' for y in ALLY]
    open(f'{O}/div.md', 'w').write('\n'.join(L) + '\n')
    with open(f'{O}/div.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['set', 'year', 'metric', 'value'])
        w.writerows([n, y, k, v] for n in D for y in D[n] for k, v in D[n][y].items())
    print('\n'.join(L[:60]))


if __name__ == '__main__':
    part(sys.argv[2]) if sys.argv[1] == 'part' else tab()
