"""B21 section 3 trend table (setting as B20 section 3: 2019, 2020 x 4, real daily means + real n_L -> 3-h skeleton, same random numbers).
Fixed rows real / S1 (B20's trend_base) / F / C24s (B20 chosen checkpoints), then for N1 and N2 every checkpoint with and without the
two-end constraint. One watcher for both columns; stops when both COL.json exist and every checkpoint is read.
python -m b1.b21_trend [N1,N2]      -> b1/out/b21/trend.md, trend.json"""
import glob
import json
import os
import re
import sys
import time

import numpy as np

os.environ.setdefault('B9_EXACT', '2')
import b1.b13_gen as G13          # noqa: E402,F401
import b1.b20_gen as BG           # noqa: E402
import b1.b20_trend as TR         # noqa: E402
import b1.b21_lib as L21          # noqa: E402
from b1.core import CALM          # noqa: E402
from b1.prep import OUT           # noqa: E402

O = f'{OUT}/b21'
MD = f'{OUT}/b21/m'
STEP = lambda f: int(re.search(r'@(\d+)', f).group(1))


def runs_all(x):
    z = np.concatenate([[0], x.astype(int), [0]])
    d = np.diff(z)
    s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    return s, e - s


def met21(m, nL):
    """B21 additions for one year: skeleton low runs, n_L = 8 days, midnight ratios (table B)."""
    nd = len(nL)
    m = m[:nd * 8].astype(float)
    yf = nd / 365.
    lo = (m < CALM).reshape(nd, 8)
    o = {}
    s, Ln = runs_all(lo.ravel())
    o['run16'] = float((Ln >= 16).sum() / yf)
    o['runmax'] = float(Ln.max() * 3) if len(Ln) else 0.
    k8 = nL == 8
    o['all8'] = float(lo[k8].all(1).mean()) if k8.any() else np.nan
    k0 = nL == 0
    o['any0'] = float(lo[k0].any(1).mean()) if k0.any() else np.nan
    a = (nL[1:] == 8) & (nL[:-1] >= 1) & (nL[:-1] <= 7)
    o['lastlow'] = float(lo[:-1][a, 7].mean()) if a.any() else np.nan
    b = (nL[:-1] == 8) & (nL[1:] >= 1) & (nL[1:] <= 7)
    o['firstlow'] = float(lo[1:][b, 0].mean()) if b.any() else np.nan
    return o


def row(R, real=False):
    o = TR.row(R, real)
    rs = []
    for k, q in enumerate(R['rep']):
        mr = np.asarray(q['h'][3]['V'], float)
        rs.append(met21(mr if real else R['V3'][k], np.asarray(R['nL'][k])))
    o.update({k: float(np.nanmean([r[k] for r in rs])) for k in rs[0]})
    return o


def skel21(col, group='hold', ns=TR.NS, force=True):
    ck = L21.install(col)
    orig = BG.install
    BG.install = lambda c, k=None: None
    try:
        return TR.skeleton(col, ck, group, ns, force)
    finally:
        BG.install = orig


KEYS = [('run16', 'skeleton low 段≥16 块/年'), ('runmax', '最长 skeleton low 段 (h)'), ('midnight', '跨午夜 low 段/年'), ('all8', 'n_L=8 天 8 块全 low'),
        ('any0', 'n_L=0 天出现 low'), ('lastlow', 'P(d 末块 low | n_L(d+1)=8)'), ('firstlow', 'P(d+1 首块 low | n_L(d)=8)'), ('day_abs', '每天 low 块 |实际−n_L|'),
        ('mix1', 'mixed 距离≥1 /年'), ('sw', 'switch 对/年'), ('low12', '1–2 块 low 段/年'), ('thr', 'm3 在 4.47±0.3'), ('r12', '12h 内 std 比'),
        ('r24', '一天内 std 比'), ('d3', 'dead W3/年'), ('d4', 'dead W4/年'), ('d5', 'dead W5/年')]


def write(rows):
    json.dump(rows, open(f'{O}/trend.json', 'w'), indent=1)
    L = [f'# B21 趋势表（2019、2020 × {TR.NS}，真实 daily mean + 真实 n_L → 3-h skeleton，同一组随机数）', '',
         '| 行 | ' + ' | '.join(n for _, n in KEYS) + ' |', '|' + '---|' * (len(KEYS) + 1)]
    for nm, r in rows.items():
        L.append(f'| {nm} | ' + ' | '.join('–' if r.get(k) is None or (isinstance(r.get(k), float) and np.isnan(r[k])) else f'{r[k]:.3f}' for k, _ in KEYS) + ' |')
    open(f'{O}/trend.md', 'w').write('\n'.join(L) + '\n')


def main(cols):
    os.makedirs(O, exist_ok=True)
    rows = json.load(open(f'{O}/trend.json')) if os.path.exists(f'{O}/trend.json') else {}
    if 'real' not in rows:
        R = TR.skeleton(None, None)
        rows['real'], rows['S1'] = row(R, True), row(R)
        write(rows)
    for c in ('F', 'C24s'):
        if c not in rows:
            R = skel21(c)
            rows[c] = row(R)
            rows[c].update(end_bad=L21.STAT['end_bad'])
            write(rows)
            print(c, {k: round(v, 3) for k, v in rows[c].items() if isinstance(v, float)}, flush=True)
    while True:
        todo = []
        for c in cols:
            for f in sorted(glob.glob(f'{MD}/{c}@*.pt'), key=STEP):
                for e in ('', '-e'):
                    nm = f'{c}{e}@{STEP(f)}'
                    if nm not in rows:
                        todo.append((c, e, STEP(f), nm))
        for c, e, st, nm in todo:
            t0 = time.time()
            os.environ['B21_CK'] = f'{MD}/{c}@{st}.pt'
            R = skel21(c + e)
            rows[nm] = row(R)
            rows[nm].update(csdead=R['csdead'], end_bad=L21.STAT['end_bad'], end_days=L21.STAT['end_days'])
            write(rows)
            print(nm, {k: round(v, 3) for k, v in rows[nm].items() if isinstance(v, float)}, f'{time.time() - t0:.0f}s', flush=True)
        os.environ.pop('B21_CK', None)
        if all(os.path.exists(f'{MD}/{c}.json') for c in cols) and not todo:
            break
        time.sleep(60)
    print('trend done', flush=True)


if __name__ == '__main__':
    main(sys.argv[1].split(',') if len(sys.argv) > 1 else ['N1', 'N2'])
