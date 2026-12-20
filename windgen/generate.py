"""Generate synthetic years and write one csv per synthetic year.

python -m windgen.generate --years 2024 --n 4 --seed 1 [--out samples]
-> OUT/YEAR/*.csv (time_utc, wind_ms, ghi_wm2) + OUT/manifest.csv (passed = all 12 month blocks within the calm-hours tolerance)

Every sample is written, also the ones in which a month block stayed outside the tolerance (the nearest attempt is kept there);
the manifest marks them. ghi_wm2 has no upper limit, see "Known problems" in the README.
"""
import argparse
import csv
import os

import numpy as np

from windgen.blocks import Blocks


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--years', default='2024', help='source years, comma separated or a-b, 2005-2025')
    p.add_argument('--n', type=int, default=4, help='synthetic years per source year')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--out', default='samples')
    a = p.parse_args()
    ys = []
    for s in a.years.split(','):
        q = [int(x) for x in s.split('-')]
        ys += range(q[0], q[-1] + 1)
    assert all(2005 <= y <= 2025 for y in ys), 'source years are 2005-2025'
    K = Blocks(ys, a.n, 2300000 + 10000 * a.seed).run()
    v, g = (K.A[k].cpu().numpy() for k in ('v', 'ghi'))
    nd, ok, tr = K.ndy[K.yi].cpu().numpy(), K.log['ok'].astype(bool), K.log['tries']
    M = []
    for r in range(len(v)):
        y, j, n = ys[r // a.n], r % a.n, int(nd[r]) * 24
        os.makedirs(f'{a.out}/{y}', exist_ok=True)
        f = f'{y}/{y}_s{a.seed}_{j:02d}.csv'
        t = (np.datetime64(f'{y}-01-01T00', 'h') + np.arange(n)).astype(str)
        with open(f'{a.out}/{f}', 'w') as fh:
            fh.write('time_utc,wind_ms,ghi_wm2\n')
            fh.writelines(f'{x},{b:.4f},{c:.3f}\n' for x, b, c in zip(t, v[r, :n], g[r, :n]))
        M.append(dict(file=f, source_year=y, seed=a.seed, sample=j, passed=bool(ok[r].all()),
                      blocks_not_passed=' '.join(str(b + 1) for b in np.where(~ok[r])[0]), tries_per_block=' '.join(map(str, tr[r]))))
    with open(f'{a.out}/manifest.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(M[0]))
        w.writeheader(), w.writerows(M)
    print('wrote', len(M), 'synthetic years to', a.out, 'passed', sum(m['passed'] for m in M))


if __name__ == '__main__':
    main()
