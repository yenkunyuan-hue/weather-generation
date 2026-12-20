"""Read-only: for generated hours with k > 1.5 and sun > 10 deg, the clearness of the 3-h / 6-h / 12-h / day segment they are in."""
import pickle, sys, os, zipfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b23_k import OUT, UP, npz, elev
pc = lambda a, q: a[int(q * (len(a) - 1) + .5)]
D = UP(open(f'{OUT}/b4prep.pkl', 'rb')).load()
Q = dict(zip(D['yr_tr_years'], D['yr_tr'])); Q.update({2019: D['yr_ho'][0], 2020: D['yr_ho'][1], **{y: D['ev'][y] for y in range(2021, 2026)}})
C = {y: q['cs'].list() for y, q in Q.items()}; GR = {y: q['ghi'].list() for y, q in Q.items()}
E = {y: [elev(y, h) if C[y][h] > 0 else -9 for h in range(24 * 365)] for y in C}
def go(it):
    n = 0; s = {3: [], 6: [], 12: [], 24: []}
    for y, g in it:
        c, e = C[y], E[y]
        for h in range(8760):
            if e[h] > 10 and g[h] > 1.5 * c[h]:
                n += 1
                for K in s: a = h // K * K; s[K].append(sum(g[a:a + K]) / sum(c[a:a + K]))
    return n, s
def gen():
    for s in '123':
        z = zipfile.ZipFile(f'{OUT}/b23/gen/F-eL_rtail_s{s}a.npz'); (N, H), g = npz(z, 'ghi'); ys = npz(z, 'years')[1]
        for r in range(N): yield int(ys[r // 8]), g[r * H:r * H + H]
n, s = go(gen()); print('gen hours', n, n / 504)
for K, a in s.items(): a.sort(); print(K, 'share >1.5 %.3f >1.2 %.3f' % (sum(x > 1.5 for x in a) / n, sum(x > 1.2 for x in a) / n), 'p50 %.2f' % pc(a, .5))
def top(it, K):
    return max((sum(g[a:a + K]) / sum(C[y][a:a + K]) for y, g in it for a in range(0, 8760, K) if max(E[y][a:a + K]) > 10), default=0)
for K in (3, 6, 12, 24): print('max segment k, sun > 10', K, 'real %.2f' % top(GR.items(), K), 'gen s1a %.2f' % top(((y, g) for i, (y, g) in enumerate(gen()) if i < 168), K))
