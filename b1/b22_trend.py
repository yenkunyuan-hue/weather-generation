"""B22 section 4 trend table (setting as B21 section 3: 2019, 2020 x 4, real daily means + real n_L -> 3-h skeleton, same random numbers).
Fixed rows real / S1 / F / C24s / F-e / C24s-e, then CU / CUw / FU / NU every checkpoint (rule U on, as in training and sampling).
python -m b1.b22_trend [CU,CUw,FU,NU]      -> b1/out/b22/trend.md, trend.json"""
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
import b1.b21_trend as T21        # noqa: E402
import b1.b22_lib as U            # noqa: E402
from b1.core import CALM          # noqa: E402
from b1.prep import OUT           # noqa: E402

O = f'{OUT}/b22'
MD = f'{OUT}/b22/m'
STEP = lambda f: int(re.search(r'@(\d+)', f).group(1))


def skel22(col, group='hold', ns=TR.NS, force=True):
    ck = U.install(col)
    orig = BG.install
    BG.install = lambda c, k=None: None
    try:
        return TR.skeleton(col, ck, group, ns, force)
    finally:
        BG.install = orig


def row(R, real=False):
    o = T21.row(R, real)
    ny = 0.
    up, dn = [], []
    for k, q in enumerate(R['rep']):
        nd = q['ndays']
        m = np.asarray(q['h'][3]['V'], float)[:nd * 8] if real else R['V3'][k][:nd * 8]
        up.append(((m >= CALM) & (m < CALM + .3)).mean())
        dn.append(((m > CALM - .3) & (m < CALM)).mean())
        ny += nd / 365.
    o['band_up'], o['band_dn'] = float(np.mean(up)), float(np.mean(dn))
    if not real:
        o['unc3'], o['unc4'] = U.STAT['uncon'][3] / ny, U.STAT['uncon'][4] / ny
        o['contra'] = U.STAT['contra'] / ny
    return o


KEYS = [('run16', 'skeleton low 段≥16 块/年'), ('runmax', '最长 skeleton low 段 (h)'), ('midnight', '跨午夜 low 段/年'), ('lastlow', 'P(d 末块 low | n_L(d+1)=8)'),
        ('firstlow', 'P(d+1 首块 low | n_L(d)=8)'), ('all8', 'n_L=8 天 8 块全 low'), ('day_abs', '每天 low 块 |实际−n_L|'), ('d3', 'dead W3/年'), ('d4', 'dead W4/年'),
        ('d5', 'dead W5/年'), ('unc3', '未约束 count split 1d→12h /年'), ('unc4', '未约束 count split 12h→6h /年'), ('mix1', 'mixed 距离≥1 /年'), ('sw', 'switch 对/年'),
        ('low12', '1–2 块 low 段/年'), ('band_up', 'm3∈[4.47,4.77)'), ('band_dn', 'm3∈(4.17,4.47)'), ('r12', '12h 内 std 比'), ('r24', '一天内 std 比')]


def write(rows):
    json.dump(rows, open(f'{O}/trend.json', 'w'), indent=1)
    L = [f'# B22 趋势表（2019、2020 × {TR.NS}，真实 daily mean + 真实 n_L → 3-h skeleton，同一组随机数；规则 U 训练和采样都带）', '',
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
        rows['S1'].pop('unc3', None), rows['S1'].pop('unc4', None)
        write(rows)
    for c in ('F', 'C24s', 'F-e', 'C24s-e'):
        if c not in rows:
            rows[c] = row(skel22(c))
            write(rows)
            print(c, {k: round(v, 3) for k, v in rows[c].items() if isinstance(v, float)}, flush=True)
    while True:
        todo = [(c, STEP(f)) for c in cols for f in sorted(glob.glob(f'{MD}/{c}@*.pt'), key=STEP) if f'{c}@{STEP(f)}' not in rows]
        for c, st in todo:
            t0 = time.time()
            os.environ['B22_CK'] = f'{MD}/{c}@{st}.pt'
            R = skel22(c)
            rows[f'{c}@{st}'] = row(R)
            rows[f'{c}@{st}'].update(csdead=R['csdead'])
            write(rows)
            print(f'{c}@{st}', {k: round(v, 3) for k, v in rows[f'{c}@{st}'].items() if isinstance(v, float)}, f'{time.time() - t0:.0f}s', flush=True)
        os.environ.pop('B22_CK', None)
        if all(os.path.exists(f'{MD}/{c}.json') for c in cols) and not todo:
            break
        time.sleep(60)
    print('trend done', flush=True)


if __name__ == '__main__':
    main(sys.argv[1].split(',') if len(sys.argv) > 1 else ['CU', 'CUw', 'FU', 'NU'])
