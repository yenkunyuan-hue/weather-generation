"""B23 quick seed readings without numpy (login node). python3 b1/b23_quick.py NAME..."""
import json, os, sys, zipfile
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b22_season import OUT, npz, runs


def one(v):
    n = len(v); yf = n / 8760
    L = [l for _, l in runs([x < 4.47 for x in v])]; c = sum(L)
    H = [l for _, l in runs([x > 11.78 for x in v])]
    d = [b - a for a, b in zip(v, v[1:])]; m = sum(d) / len(d); s = (sum((x - m) ** 2 for x in d) / len(d)) ** .5
    return dict(n48=sum(l >= 48 for l in L) / yf, longest=max(L), c48=sum(l for l in L if l >= 48) / c, l12=sum(l <= 2 for l in L) / yf, l6=sum(l <= 6 for l in L) / yf,
                sig=s, hw12=sum(l >= 12 for l in H) / yf, hwmax=max(H))


def f(nm):
    z = zipfile.ZipFile(f'{OUT}/b23/gen/{nm}.npz')
    (N, H), v = npz(z, 'v'); _, ys = npz(z, 'years'); nd = npz(z, 'ndays')[1]; ns = N // len(ys)
    fo, tr, ok = (npz(z, k)[1] for k in ('L_first_ok', 'L_tries', 'L_ok'))
    R = [dict(one(v[r * H:r * H + 24 * nd[r // ns]]), y=ys[r // ns], ok=sum(ok[12 * r:12 * r + 12]), first=sum(fo[12 * r:12 * r + 12]) / 12, tries=sum(tr[12 * r:12 * r + 12]) / 12) for r in range(N)]
    return nm, R


if __name__ == '__main__':
    real = {int(k): v for k, v in json.load(open(f'{OUT}/b23/met/_real.json')).items()}
    m = lambda a: sum(a) / len(a)
    print('real', {k: round(m([r[k] for r in real.values()]), 3) for k in ('n48', 'longest', 'c48', 'l12', 'l6', 'hw12', 'hwmax')})
    with Pool(3) as p:
        for nm, R in p.imap(f, sys.argv[1:]):
            for g, ys in (('all', range(2005, 2026)), ('train', range(2005, 2019)), ('hold', (2019, 2020)), ('eval', range(2021, 2026))):
                X = [o for o in R if o['y'] in ys]
                o = {k: round(m([x[k] for x in X]), 3) for k in ('n48', 'longest', 'c48', 'l12', 'l6', 'hw12', 'hwmax', 'first', 'tries')}
                print(nm, g, o, 'sig %+.2f%%' % (100 * m([x['sig'] / real[x['y']]['sig'] - 1 for x in X])), 'stuck/yr %.3f' % (12 - m([x['ok'] for x in X])))
