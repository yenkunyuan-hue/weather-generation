"""Read-only: clearness k = GHI / clear-sky GHI (hours with clear-sky > 20 W/m2) of stored F-eL + A_r samples against real. stdlib only.
python3 b1/b23_k.py -> b1/out/b23/k.md"""
import array, math, os, pickle, sys, zipfile
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b22_season import OUT, UP, npz
F = [f'F-eL_rtail_s{s}{p}' for s in '123' for p in 'ab']
LAT, LON = math.radians(55.03), 9.28
EB = ['< 5°', '5–10°', '10–20°', '> 20°']
TH = (1.0, 1.2, 1.5)


def elev(y, h):
    """solar elevation (deg) at the hour midpoint, UTC (NOAA low-precision formulas)."""
    import datetime as dt
    n = (dt.date(y, 1, 1) - dt.date(2000, 1, 1)).days - .5 + (h + .5) / 24
    g = math.radians((357.529 + .98560028 * n) % 360); q = (280.459 + .98564736 * n) % 360
    L = math.radians(q + 1.915 * math.sin(g) + .020 * math.sin(2 * g)); e = math.radians(23.439 - 3.6e-7 * n)
    ra = math.atan2(math.cos(e) * math.sin(L), math.cos(L)); dec = math.asin(math.sin(e) * math.sin(L))
    ha = math.radians((280.46061837 + 360.98564736629 * n + LON) % 360) - ra
    return math.degrees(math.asin(math.sin(LAT) * math.sin(dec) + math.cos(LAT) * math.cos(dec) * math.cos(ha)))


def scan(g, I):
    """I: list of (hour, clear-sky, bin) -> k values per bin, counts of k > TH per bin, attribution of k > 1.2."""
    K = [array.array('f') for _ in EB]; C = [[0] * 4 for _ in TH]; at = [0, 0, 0, 0]
    hr = {}
    for h, c, b in I:
        k = g[h] / c; K[b].append(k)
        for i, t in enumerate(TH):
            if k > t * (1 + 1e-4): C[i][b] += 1
        if k > 1.2: hr[h] = k
    cs = {h: c for h, c, _ in I}
    for h in hr:                                          # is the 3-h / 1-day clearness itself above 1 / 1.2?
        s = h // 3 * 3; a = [x for x in (s, s + 1, s + 2) if x in cs]; k3 = sum(g[x] for x in a) / sum(cs[x] for x in a)
        at[0] += 1; at[1] += k3 > 1.2; at[2] += k3 > 1.0; at[3] += cs[h] > 100
    return K, C, at


def f(a):
    nm, I = a
    z = zipfile.ZipFile(f'{OUT}/b23/gen/{nm}.npz'); (N, H), g = npz(z, 'ghi'); ys = [int(y) for y in npz(z, 'years')[1]]; ns = N // len(ys)
    R = [scan(g[r * H:r * H + H], I[ys[r // ns]]) for r in range(N)]
    K = [array.array('f') for _ in EB]
    for k, _, _ in R:
        for b in range(4): K[b].extend(k[b])
    return K, [[sum(r[1][i][b] for r in R) for b in range(4)] for i in range(3)], [sum(r[2][i] for r in R) for i in range(4)], N, [max(max(x) for x in r[0] if x) for r in R]


def merge(P):
    K = [array.array('f') for _ in EB]
    for p in P:
        for b in range(4): K[b].extend(p[0][b])
    return [sorted(k) for k in K]


if __name__ == '__main__':
    D = UP(open(f'{OUT}/b4prep.pkl', 'rb')).load()
    Q = dict(zip(D['yr_tr_years'], D['yr_tr'])); Q.update({2019: D['yr_ho'][0], 2020: D['yr_ho'][1], **{y: D['ev'][y] for y in range(2021, 2026)}})
    I, RR = {}, []
    for y, q in Q.items():
        n = 24 * (366 if y % 4 == 0 else 365); c, g = q['cs'].list(), q['ghi'].list(); L = []
        for h in range(n):
            if c[h] > 0:
                e = elev(y, h); L.append((h, c[h], 0 if e < 5 else 1 if e < 10 else 2 if e < 20 else 3))
        I[y] = L; RR.append(scan(g, L))
    del D, Q
    Y = sum(8784 if y % 4 == 0 else 8760 for y in I) / 8760
    with Pool(2) as p: G = p.map(f, [(n, I) for n in F], 1)
    kr, kg = merge(RR), merge(G); nr = sum(g[3] for g in G) / 21
    pc = lambda a, q: a[int(q * (len(a) - 1) + .5)]
    O = [f'每年样本数 {nr:.0f}；只算 clear-sky > 20 W/m² 的小时', '', '| 太阳高度角 | 小时/年 | p50 real/gen | p99 | p99.9 | max |', '|---|---|---|---|---|---|']
    for b, e in enumerate(EB + ['全部']):
        a, c = (kr[b], kg[b]) if b < 4 else (sorted(sum(kr, [])), sorted(sum(kg, [])))
        O.append(f'| {e} | {len(a) / Y:.0f} | ' + ' | '.join(f'{pc(a, q):.3f} / {pc(c, q):.3f}' for q in (.5, .99, .999, 1)) + ' |')
    O += ['', '| k 超过 | ' + ' | '.join(EB + ['合计']) + ' |', '|---|' + '---|' * 5]
    for i, t in enumerate(TH):
        r = [sum(x[1][i][b] for x in RR) / Y for b in range(4)]; g = [sum(x[1][i][b] for x in G) / Y / nr for b in range(4)]
        O.append(f'| {t} | ' + ' | '.join(f'{a:.2f} / {c:.2f}' for a, c in zip(r + [sum(r)], g + [sum(g)])) + ' |')
    for nm, X, m in (('real', RR, 1), ('gen', G, nr)):
        s = [sum(x[2][i] for x in X) for i in range(4)]
        O.append(f'\n{nm}: k>1.2 {s[0] / Y / m:.2f} h/yr; of these 3-h k>1.2 {s[1] / max(s[0], 1):.3f}, 3-h k>1.0 {s[2] / max(s[0], 1):.3f}, clear-sky>100 {s[3] / max(s[0], 1):.3f}')
    mx = sorted(sum((g[4] for g in G), [])); O.append(f'\nyearly max k per sample p10/p50/p90: {pc(mx, .1):.2f} {pc(mx, .5):.2f} {pc(mx, .9):.2f}')
    open(f'{OUT}/b23/k.md', 'w').write('\n'.join(O) + '\n'); print('\n'.join(O))
