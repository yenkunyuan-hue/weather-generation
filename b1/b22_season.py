"""Read-only seasonal readings on stored full-chain samples; stdlib only (runs where numpy is missing).
python3 b1/b22_season.py -> b1/out/b22/season.md"""
import array, ast, datetime as dt, pickle, random, struct, zipfile

OUT = 'b1/out'
CALM = 4.47
GR = dict(train=list(range(2005, 2019)), hold=[2019, 2020], eval=list(range(2021, 2026)))
COL = {'S1': 'b16/gen/FULL_S1_s0_', 'F-eL + A_r': 'b22/gen/FULL_B22-F-eL-bP_s0_', 'F-e + A_r': 'b22/gen/FULL_B22-F-e-bP_s0_',
       'C24s + A_r': 'b21/gen/FULL_B21-C24s-AR1000_s0_'}
SE = ['DJF', 'MAM', 'JJA', 'SON']


# ---- numpy-free readers
class Arr:
    def __init__(s, *a): pass
    def __setstate__(s, st):
        _, s.shape, s.dt, s.fo, s.raw = st
    def list(s):
        return decode(s.raw, s.dt.code)


class Dt:
    def __init__(s, code, *a): s.code = code
    def __setstate__(s, st): s.st = st


class Stub:
    def __init__(s, *a, **k): s.a = a
    def __call__(s, *a, **k): return Stub()
    def __setstate__(s, st): s.st = st
    def __setitem__(s, k, v): pass
    def append(s, x): pass
    def extend(s, x): pass


class UP(pickle.Unpickler):
    def find_class(s, m, n):
        if n == '_reconstruct': return lambda *a: Arr()
        if n == 'ndarray': return Arr
        if n == 'dtype': return Dt
        if n == 'scalar': return lambda d, b=None: (decode(b, d.code)[0] if isinstance(b, bytes) and d.code[:1] in 'fiub' else (d, b))
        if n == '_frombuffer': 
            def fb(b, d, sh, o):
                a = Arr(); a.shape, a.dt, a.raw = sh, d, bytes(b); return a
            return fb
        if n == 'encode': return lambda x, e: x.encode(e)
        if m in ('builtins', 'collections'): return super().find_class(m, n)
        return Stub
    def persistent_load(s, pid): return Stub()


def decode(b, c):
    c = c.lstrip('<|=')
    a = array.array({'f4': 'f', 'f8': 'd', 'i8': 'q', 'i4': 'i', 'i1': 'b', 'b1': 'b', 'u1': 'B'}[c]); a.frombytes(b)
    return a


def npz(z, n):
    b = z.read(n + '.npy')
    k = 2 if b[6] == 1 else 4
    L = struct.unpack('<H' if k == 2 else '<I', b[8:8 + k])[0]
    h = ast.literal_eval(b[8 + k:8 + k + L].decode())
    return h['shape'], decode(b[8 + k + L:], h['descr'])


# ---- readings
def runs(x):
    o, s = [], None
    for i, q in enumerate(x):
        if q and s is None: s = i
        elif not q and s is not None: o.append((s, i - s)); s = None
    if s is not None: o.append((s, len(x) - s))
    return o


def pct(a, p):
    a = sorted(a); k = (len(a) - 1) * p / 100; i = int(k)
    return a[i] + (a[min(i + 1, len(a) - 1)] - a[i]) * (k - i)


mean = lambda a: sum(a) / len(a)


def one(v, nL, y, hi):
    nd = len(nL); v = v[:nd * 24]; yf = nd / 365
    d0 = dt.date(y, 1, 1)
    sea = [((d0 + dt.timedelta(d)).month % 12) // 3 for d in range(nd)]
    o = {}
    lu = [(sea[int(s + L / 2 - .5) // 24], L) for s, L in runs([q < CALM for q in v])]
    hw = [(sea[int(s + L / 2 - .5) // 24], L) for s, L in runs([q > hi for q in v])]
    d8 = [(sea[int(s + L / 2 - .5)], L) for s, L in runs([q == 8 for q in nL])]
    o['n2cal'] = sum(L <= 2 for _, L in lu) / yf
    for k in [0, 1, 2, 3, 'all']:
        a = [L for s, L in lu if k in (s, 'all')]
        o['le6', k] = sum(L <= 6 for L in a) / yf
        o['6_24', k] = sum(6 < L <= 24 for L in a) / yf
        o['24_48', k] = sum(24 < L < 48 for L in a) / yf
        o['ge48', k] = sum(L >= 48 for L in a) / yf
        o['long', k] = max(a, default=0)
        b = [L for s, L in hw if k in (s, 'all')]
        o['hw12', k] = sum(L >= 12 for L in b) / yf
        o['hwmax', k] = max(b, default=0)
        c = [L for s, L in d8 if k in (s, 'all')]
        o['d1', k] = sum(c) / yf
        o['d2', k] = sum(L >= 2 for L in c) / yf
        o['d3', k] = sum(L >= 3 for L in c) / yf
    o['hwfrac'] = sum(q > hi for q in v) / len(v)
    return o


def main():
    D = UP(open(f'{OUT}/b4prep.pkl', 'rb')).load()
    Q = dict(zip([int(y) for y in D['yr_tr_years']], D['yr_tr']))
    Q.update({2019: D['yr_ho'][0], 2020: D['yr_ho'][1]}); Q.update({Y: D['ev'][Y] for Y in range(2021, 2026)})
    V = {y: (q['v'].list(), int(q['ndays'])) for y, q in Q.items()}
    al = [x for v, nd in V.values() for x in v[:nd * 24]]
    hi = pct(al, 90)
    hit = pct([x for y, (v, nd) in V.items() if y < 2019 for x in v[:nd * 24]], 90)
    R = {}
    for y, (v, nd) in V.items():
        m = [(v[3 * i] + v[3 * i + 1] + v[3 * i + 2]) / 3 for i in range(nd * 8)]
        R[y] = [one(v, [sum(x < CALM for x in m[8 * d:8 * d + 8]) for d in range(nd)], y, hi)]
    S = {'real': R}
    for c, p in COL.items():
        S[c] = {}
        for g in GR:
            z = zipfile.ZipFile(f'{OUT}/{p}{g}.npz')
            (N, H), v = npz(z, 'v'); (_, B), c3 = npz(z, 'c3'); _, ys = npz(z, 'years')
            ns = N // len(ys)
            for i, y in enumerate(ys):
                nd = V[y][1]
                S[c][y] = [one(v[r * H:r * H + H], [sum(c3[r * B + 8 * d:r * B + 8 * d + 8]) for d in range(nd)], y, hi)
                           for r in range(i * ns, i * ns + ns)]
    Y = sorted(R); W = []
    P = lambda *a: (W.append(' '.join(map(str, a))), print(*a))
    flat = lambda c, k, yy=Y: [o[k] for y in yy for o in S[c][y]]
    rng = random.Random(0); BS = [[rng.choice(Y) for _ in Y] for _ in range(2000)]

    def ci(c, k):
        d = {y: mean([o[k] for o in S[c][y]]) - R[y][0][k] for y in Y}
        b = sorted(mean([d[y] for y in q]) for q in BS)
        return b[50], b[1949]
    cols = list(S)
    head = '| | ' + ' | '.join(cols) + ' |\n|' + '---|' * (len(cols) + 1)
    P(f'p90 = {hi:.2f} m/s (21 real years; training years only {hit:.2f}); years {len(Y)}; ndays {sorted({nd for _, nd in V.values()})}')
    P('check: 1-2 h /yr', {c: round(mean(flat(c, 'n2cal')), 3) for c in cols}, '; hours > p90', {c: round(mean(flat(c, 'hwfrac')), 4) for c in cols})

    def row(n, f): P(f'| {n} | ' + ' | '.join(f(c) for c in cols) + ' |')
    P('\n## 1 longest lull per year\n' + head)
    for T in (72, 100):
        row(f'>= {T} h', lambda c: f"{100 * mean([x >= T for x in flat(c, ('long', 'all'))]):.1f}% ({sum(x >= T for x in flat(c, ('long', 'all')))}/{len(flat(c, ('long', 'all')))})")
    sets = lambda c: [[S[c][y][j]['long', 'all'] for y in Y] for j in range(8)] if c != 'real' else [flat(c, ('long', 'all'))]
    for T in (72, 100):
        row(f'>= {T} h, count in each of the 8 sets of 21 years', lambda c: ' '.join(str(sum(x >= T for x in s)) for s in sets(c)))
    for p in (50, 90):
        row(f'p{p}', lambda c: f"{pct(flat(c, ('long', 'all')), p):.1f}")
    row('max', lambda c: f"{max(flat(c, ('long', 'all')))}")
    row('max of each set of 21', lambda c: ' '.join(str(max(s)) for s in sets(c)))
    for g, yy in GR.items():
        row(f'{g}: >= 72 / >= 100 / p50', lambda c: f"{100 * mean([x >= 72 for x in flat(c, ('long', 'all'), yy)]):.0f}% / {100 * mean([x >= 100 for x in flat(c, ('long', 'all'), yy)]):.0f}% / {pct(flat(c, ('long', 'all'), yy), 50):.0f}")

    def tab(t, ks, qs=()):
        P(f'\n## {t}  (mean per year; * = 95% bootstrap CI over source years of (gen - real) excludes 0)\n' + head)
        for k, n in ks:
            for s in [0, 1, 2, 3, 'all']:
                def f(c):
                    x = mean(flat(c, (k, s)))
                    if c == 'real': return f'{x:.2f}'
                    l, h = ci(c, (k, s)); return f'{x:.2f}' + ('*' if l > 0 or h < 0 else '')
                row(f"{n} {SE[s] if s != 'all' else 'year'}", f)
        for k, n in qs:
            for s in [0, 1, 2, 3, 'all']:
                row(f"{n} {SE[s] if s != 'all' else 'year'} p50 / p90 / max", lambda c: f'{pct(flat(c, (k, s)), 50):.0f} / {pct(flat(c, (k, s)), 90):.0f} / {max(flat(c, (k, s)))}')
    tab('2 lulls by season', [('le6', '<= 6 h'), ('6_24', '6-24 h'), ('24_48', '24-48 h'), ('ge48', '>= 48 h')], [('long', 'longest')])
    tab('3 strong wind', [('hw12', '>= 12 h above p90')], [('hwmax', 'longest')])
    ss = lambda c: [[S[c][y][j]['hwmax', 'all'] for y in Y] for j in range(8)] if c != 'real' else [flat(c, ('hwmax', 'all'))]
    for T in (72, 100):
        row(f'longest strong wind >= {T} h, share of years', lambda c: f"{100 * mean([x >= T for x in flat(c, ('hwmax', 'all'))]):.1f}%")
        row(f'longest strong wind >= {T} h, count per set of 21', lambda c: ' '.join(str(sum(x >= T for x in q)) for q in ss(c)))
    row('p90 of each set of 21', lambda c: ' '.join(f'{pct(q, 90):.0f}' for q in ss(c)))
    row('max of each set of 21', lambda c: ' '.join(str(max(q)) for q in ss(c)))
    tab('4 state layer', [('d1', 'all-low days'), ('d2', '>= 2 d runs'), ('d3', '>= 3 d runs')])
    P('\n95% CI of (gen - real), selected:')
    for k in [(a, s) for a in ('ge48', 'hw12', 'd2', 'd3') for s in [0, 1, 2, 3, 'all']]:
        P(k, {c: '%.2f..%.2f' % ci(c, k) for c in cols[1:]})
    P('real longest by year:', {y: R[y][0]['long', 'all'] for y in Y})
    open(f'{OUT}/b22/season.md', 'w').write('\n'.join(W) + '\n')


if __name__ == "__main__":
    main()
