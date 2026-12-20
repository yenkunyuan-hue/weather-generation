"""B23: where the generated GHI is above what is physically possible (CPU). python -m b1.b23_sun -> b1/out/b23/sun.md"""
import numpy as np
from b1.b15_check import years
from b1.b23_met import ALLY, GR, O, OLD

_, Q = years()
L = ['| 样本 | 年最大 GHI | >1000 W/m² 的小时/年 | > 1.2×clear-sky 且 cs>100 /年 | 最大 GHI 时的 clear-sky / 小时(UTC) 中位 | 3 h 能量和真实链路一致：日总量/cs 日总量 最大 |', '|---|---|---|---|---|---|']


def row(nm, it):
    mx, n1, n2, cs_, h_, dk = [], [], [], [], [], []
    for y, g in it:
        n = Q[y]['ndays'] * 24
        g, c = np.asarray(g[:n], float), np.asarray(Q[y]['cs'][:n], float)
        i = g.argmax()
        mx.append(g[i]), n1.append((g > 1000).sum()), n2.append(((g > 1.2 * c) & (c > 100)).sum()), cs_.append(c[i]), h_.append(i % 24)
        dk.append((g.reshape(-1, 24).sum(1) / c.reshape(-1, 24).sum(1)).max())
    L.append(f'| {nm} | {np.mean(mx):.0f}（最大 {np.max(mx):.0f}） | {np.mean(n1):.1f} | {np.mean(n2):.1f} | {np.median(cs_):.0f} / {np.median(h_):.0f} | {np.mean(dk):.2f} |')


row('real', ((y, Q[y]['ghi']) for y in ALLY))
for nm, p in OLD.items():
    def it():
        for g in GR:
            Z = np.load(f'{p}{g}.npz')
            G, ys = Z['ghi'], Z['years']
            for r in range(len(G)):
                yield int(ys[r // (len(G) // len(ys))]), G[r]
    row(nm, it())
open(f'{O}/sun.md', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
