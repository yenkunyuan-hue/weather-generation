"""B23 full wind-change metrics with stdlib only (definitions of b23_met.one). python3 b1/b23_wind.py NAME... -> b1/out/b23/met/wind_NAME.json"""
import cmath, json, os, sys, zipfile
from multiprocessing import Pool
from operator import mul
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b22_season import OUT, npz, runs
W = {}


def tw(n):
    if n not in W: W[n] = [cmath.exp(-2j * cmath.pi * k / n) for k in range(n)]
    return W[n]


def fft(x):
    n = len(x)
    if n == 1: return x
    p = next((q for q in (2, 3, 5, 7) if n % q == 0), n)
    w = tw(n)
    if p == n: return [sum(map(mul, x, [w[j * k % n] for j in range(n)])) for k in range(n)]
    m = n // p; S = [fft(x[i::p]) for i in range(p)]
    S = [S[0]] + [[a * b for a, b in zip(s, w[0:m * i:i])] for i, s in enumerate(S) if i]
    R = tw(p)
    return [v for c in range(p) for v in map(sum, zip(*[[a * R[i * c % p] for a in s] if i * c % p else s for i, s in enumerate(S)]))]


def bands(a, b):
    n = len(a); ma, mb = sum(a) / n, sum(b) / n
    Z = fft([complex(x - ma, y - mb) for x, y in zip(a, b)]); r = [[0, 0], [0, 0]]
    for k in range(1, n // 2 + 1):
        f = k / n
        if f <= 1 / 6: continue
        z, c = Z[k], Z[-k].conjugate()
        i = 0 if f <= 1 / 3 else 1
        r[0][i] += abs((z + c) / 2) ** 2 / n ** 2; r[1][i] += abs((z - c) / 2) ** 2 / n ** 2
    return r


def var(x):
    m = sum(x) / len(x); return sum((a - m) ** 2 for a in x) / len(x)


def one(v):
    n = len(v); yf = n / 8760; C = 4.47; T = 1.58498
    d = [b - a for a, b in zip(v, v[1:])]; s = var(d) ** .5
    L = [l for _, l in runs([x < C for x in v])]; H = [l for _, l in runs([x > 11.78 for x in v])]
    D = [v[i:i + 24] for i in range(0, n, 24)]; dm = [sum(x) / 24 for x in D]
    o = dict(vmean=sum(v) / n, dstd=var(dm) ** .5, intra=sum(var(x) ** .5 for x in D) / len(D), calm=sum(L), n48=sum(l >= 48 for l in L) / yf, longest=max(L),
             c48=sum(l for l in L if l >= 48) / sum(L), l12=sum(l <= 2 for l in L) / yf, l6=sum(l <= 6 for l in L) / yf, sig=s, skew=sum(x ** 3 for x in d) / len(d) / s ** 3)
    o['B+'], o['B-'] = sum(x > T for x in d) / yf, sum(x < -T for x in d) / yf
    o['Xdn'] = sum(b - a < -T and a >= C > b for a, b in zip(v, v[1:])) / yf; o['Xup'] = sum(b - a > T and a < C <= b for a, b in zip(v, v[1:])) / yf
    o['xall'] = sum((a < C) != (b < C) for a, b in zip(v, v[1:])) / yf
    o['hw12'], o['hwmax'] = sum(l >= 12 for l in H) / yf, max(H)
    w = [0, 0, 0]
    for x in D:
        m3 = [sum(x[i:i + 3]) / 3 for i in range(0, 24, 3)]; m6 = [(m3[i] + m3[i + 1]) / 2 for i in (0, 2, 4, 6)]; m12 = [(m6[0] + m6[1]) / 2, (m6[2] + m6[3]) / 2]
        a, b, c = var(m12), var(m6), var(m3); w[0] += a; w[1] += b - a; w[2] += c - b
    o['W3'], o['W4'], o['W5'] = (x / len(D) for x in w)
    return o


def f(nm):
    z = zipfile.ZipFile(nm if nm.endswith('.npz') else f'{OUT}/b23/gen/{nm}.npz')
    (N, H), v = npz(z, 'v'); ys = [int(y) for y in npz(z, 'years')[1]]; ns = N // len(ys); R = []
    for i, y in enumerate(ys):
        n = 24 * (366 if y % 4 == 0 else 365)
        V = [list(v[q * H:q * H + n]) for q in range(i * ns, i * ns + ns)]
        for j in range(0, ns, 2):                                  # two real series per complex FFT, pairs inside one source year
            p = V[j:j + 2]; E = bands(p[0], p[-1])
            for k, x in enumerate(p): R.append(dict(one(x), e36=E[k][0], e3=E[k][1], y=y, j=j + k))
    if not nm.endswith('.npz'): json.dump(R, open(f'{OUT}/b23/met/wind_{nm}.json', 'w'))
    return R


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        R = f(f'{OUT}/b22/gen/FULL_B22-F-eL-b1000_s0_hold.npz')
        X = {(o['y'], o['j']): o for o in json.load(open(f'{OUT}/b23/met/F-eL_rtail_s0a.json'))}
        print(len(R), {k: max(abs(o[k] / X[o['y'], o['j']][k] - 1) if X[o['y'], o['j']][k] else 0 for o in R) for k in R[0] if k not in ('y', 'j', 'xall')})
    else:
        with Pool(2) as p: print([len(r) for r in p.map(f, sys.argv[1:], 1)])
