"""B22 5.1 diversity (CPU, existing / new full-chain samples, 21 source years x 8).
Anomaly = hourly wind minus the month x hour climatology of the training years (b15_check.climatology).
  syn-syn    the 8 samples of one source year pairwise: correlation of the anomalies block-averaged over 1 h, 1 d, 3 d, 6 d, 12 d (mean)
  syn-real   each sample with its own source year; and with the other real years (mean over them)
  NN         nearest-neighbour Euclidean distance of non-overlapping 24 h and 6 d windows of raw hourly wind (every 2nd window) to the
             source year's windows (stride 6 h, excluding nothing) and to all training years' windows; reference: each real year's windows to the
             other real years (training years, source excluded) -> ratio of medians
  lull pos   the 8 samples of a source year: circular sd (days) of the start day of the longest lull; Jaccard overlap of the 3-h low-block sets
             pairwise (syn-syn) and with the source year (syn-real)
Reference (user): R-m1, 2024, 50 samples, syn-syn 0.03 / 0.04 / 0.07 / 0.11 / 0.19.
python -m b1.b22_div [NAME=PATTERN ...]   (default: the B22 set)  -> b1/out/b22/div.md, div.json"""
import json
import os
import sys

import numpy as np

from b1.b15_check import climatology, month_hod, years
from b1.b19_read import GR
from b1.core import CALM
from b1.prep import OUT

O = f'{OUT}/b22'
AGG = (1, 24, 72, 144, 288)


def base_sets():
    S = {'S1': f'{OUT}/b16/gen/FULL_S1_s0_{{g}}.npz', 'R-m1': f'{OUT}/b18/gen/FULL_R-m1_s0_{{g}}.npz',
         'F': f'{OUT}/b20/gen/FULL_B20-F_s0_{{g}}.npz', 'C24s': f'{OUT}/b20/gen/FULL_B20-C24s_s0_{{g}}.npz',
         'C24s+A_r': f'{OUT}/b21/gen/FULL_B21-C24s-AR1000_s0_{{g}}.npz'}
    for c in ('C24s-u', 'C24s-uL', 'F-eL', 'CU', 'CUw', 'FU', 'NU'):
        for t in ('a', 'b1000', 'bP'):
            S[f'{c}-{t}'] = f'{O}/gen/FULL_B22-{c}-{t}_s0_{{g}}.npz'
    return S


def blk(x, k):
    n = len(x) // k * k
    return x[:n].reshape(-1, k).mean(1)


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def windows(v, w, stride):
    n = (len(v) - w) // stride + 1
    return np.lib.stride_tricks.sliding_window_view(v, w)[::stride][:n]


def nn(Q, R):
    """min Euclidean distance of each row of Q to the rows of R (chunks)."""
    out = np.empty(len(Q))
    r2 = (R ** 2).sum(1)
    for k in range(0, len(Q), 256):
        q = Q[k:k + 256]
        d = (q ** 2).sum(1)[:, None] + r2[None] - 2 * q @ R.T
        out[k:k + 256] = np.sqrt(np.maximum(d.min(1), 0))
    return out


def runs(x):
    z = np.concatenate([[0], x.astype(int), [0]])
    d = np.diff(z)
    s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    return s, e - s


def main(sets):
    D, Q = years()
    C = climatology(D)
    tr = list(range(2005, 2019))
    anom, raw = {}, {}
    for y, q in Q.items():
        n = q['ndays'] * 24
        m, h = month_hod(q)
        v = np.asarray(q['v'][:n], float)
        raw[y], anom[y] = v, v - C[m[:n], h[:n]]
    RW = {w: {y: windows(raw[y], w, 6) for y in Q} for w in (24, 144)}
    TRW = {w: np.concatenate([RW[w][y] for y in tr]) for w in (24, 144)}
    ref_nn = {}
    for w in (24, 144):
        d = []
        for y in tr:
            Rother = np.concatenate([RW[w][z] for z in tr if z != y])
            qy = windows(raw[y], w, w)[::2]
            d.append(nn(qy, Rother))
        ref_nn[w] = float(np.median(np.concatenate(d)))
    out = {}
    for nm, pat in sets.items():
        ss, sr, so, nns, nnt, lpos, jss, jsr = {k: [] for k in AGG}, {k: [] for k in AGG}, {k: [] for k in AGG}, {24: [], 144: []}, {24: [], 144: []}, [], [], []
        ok = False
        for g in GR:
            f = pat.format(g=g)
            if not os.path.exists(f):
                continue
            ok = True
            Z = np.load(f)
            ys = [int(y) for y in Z['years']]
            ns = len(Z['v']) // len(ys)
            for i, y in enumerate(ys):
                n = Q[y]['ndays'] * 24
                m, h = month_hod(Q[y])
                V = Z['v'][i * ns:(i + 1) * ns, :n].astype(float)
                A = V - C[m[:n], h[:n]][None]
                for k in AGG:
                    B = [blk(a, k) for a in A]
                    rb = blk(anom[y], k)
                    ss[k] += [corr(B[a], B[b]) for a in range(ns) for b in range(a + 1, ns)]
                    sr[k] += [corr(b_, rb) for b_ in B]
                    oth = [z for z in Q if z != y]
                    so[k] += [np.mean([corr(b_[:min(len(b_), len(blk(anom[z], k)))], blk(anom[z], k)[:min(len(b_), len(blk(anom[z], k)))]) for z in oth[::3]]) for b_ in B[:2]]
                for w in (24, 144):
                    for a in V[:2]:
                        qw = windows(a, w, w)[::2]
                        nns[w] += list(nn(qw, RW[w][y]))
                        nnt[w] += list(nn(qw, TRW[w]))
                st = []
                lo = (V.reshape(ns, -1, 3).mean(-1) < CALM)
                for a in V:
                    s, Ln = runs(a < CALM)
                    if len(Ln):
                        st.append(s[Ln.argmax()] / 24.)
                if len(st) > 1:
                    ang = 2 * np.pi * np.asarray(st) / 365.
                    R_ = np.abs(np.exp(1j * ang).mean())
                    lpos.append(float(np.sqrt(-2 * np.log(max(R_, 1e-9))) * 365. / (2 * np.pi)))
                lr = np.asarray(raw[y]).reshape(-1, 3).mean(1) < CALM
                J = lambda a, b: float((a & b).sum() / max((a | b).sum(), 1))
                jss += [J(lo[a], lo[b]) for a in range(ns) for b in range(a + 1, ns)]
                jsr += [J(l_, lr[:len(l_)]) for l_ in lo]
        if not ok:
            continue
        o = {f'ss{k}': float(np.mean(ss[k])) for k in AGG}
        o.update({f'sr{k}': float(np.mean(sr[k])) for k in AGG})
        o.update({f'so{k}': float(np.mean(so[k])) for k in AGG})
        for w in (24, 144):
            o[f'nn_src{w}'] = float(np.median(nns[w]) / ref_nn[w])
            o[f'nn_tr{w}'] = float(np.median(nnt[w]) / ref_nn[w])
        o['lpos_sd'] = float(np.mean(lpos))
        o['jss'], o['jsr'] = float(np.mean(jss)), float(np.mean(jsr))
        out[nm] = o
        print(nm, {k: round(v, 3) for k, v in o.items()}, flush=True)
    json.dump(dict(rows=out, ref_nn=ref_nn), open(f'{O}/div.json', 'w'), indent=1)
    K = [(f'ss{k}', f'syn–syn {nm}') for k, nm in zip(AGG, ('1 h', '1 d', '3 d', '6 d', '12 d'))] + \
        [(f'sr{k}', f'syn–源年 {nm}') for k, nm in zip(AGG, ('1 h', '1 d', '3 d', '6 d', '12 d'))] + \
        [(f'so{k}', f'syn–其他真实年 {nm}') for k, nm in zip(AGG, ('1 h', '1 d', '3 d', '6 d', '12 d'))] + \
        [('nn_src24', 'NN 24 h → 源年（/真实年间）'), ('nn_tr24', 'NN 24 h → 训练年（/真实年间）'), ('nn_src144', 'NN 6 d → 源年'), ('nn_tr144', 'NN 6 d → 训练年'),
         ('lpos_sd', '最长 lull 起始日 圆周 sd（天）'), ('jss', '3-h low 块重合 syn–syn（Jaccard）'), ('jsr', '3-h low 块重合 syn–源年')]
    cs = list(out)
    L = ['# B22 5.1 多样性（距平 = 减去训练年"月 × 小时"气候态；21 个源年 × 8）', '',
         f'NN 距离为中位数，除以真实年之间的中位数（24 h：{ref_nn[24]:.2f}，6 d：{ref_nn[144]:.2f}）；R-m1 2024 50 样本的参照 syn–syn：0.03 / 0.04 / 0.07 / 0.11 / 0.19。', '',
         '| 指标 | ' + ' | '.join(cs) + ' |', '|' + '---|' * (len(cs) + 1)]
    for k, nm in K:
        L.append(f'| {nm} | ' + ' | '.join(f'{out[c][k]:.3f}' for c in cs) + ' |')
    open(f'{O}/div.md', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    a = sys.argv[1:]
    main(dict(x.split('=', 1) for x in a) if a else base_sets())
