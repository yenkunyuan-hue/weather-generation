"""Generate synthetic years with F + A_r (or F-eL + A_r) and write one csv per synthetic year.

python -m b1.generate --years 2024 --n 4 --seed 1 [--col F|F-eL] [--rule rtail|rm1] [--out samples]
-> OUT/{COL}-Ar_{RULE}/YEAR/*.csv (time_utc, wind_ms, ghi_wm2) + manifest.csv (passed = all 12 month blocks met the rule)

Every sample is written, also the ones in which a month block never passed (the attempt with the smallest error is kept there);
the manifest marks them. ghi_wm2 has no upper limit, see "Known problems" in the README.
"""
import argparse
import csv
import os
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--years', default='2024', help='source years, comma separated or a-b, 2005-2025')
    p.add_argument('--n', type=int, default=4, help='synthetic years per source year')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--col', default='F', choices=['F', 'F-eL'])
    p.add_argument('--rule', default='rtail', choices=['rtail', 'rm1'])
    p.add_argument('--out', default='samples')
    a = p.parse_args()
    ys = []
    for s in a.years.split(','):
        q = [int(x) for x in s.split('-')]
        ys += range(q[0], q[-1] + 1)
    assert all(2005 <= y <= 2025 for y in ys), 'source years are 2005-2025'
    sys.argv = ['generate', a.col, a.rule, str(a.seed), 'a']          # some modules read sys.argv[1] when they are imported
    import numpy as np
    import torch

    import b1.b23_gen as G
    gs = G.gseed_of(a.seed, 'a')
    torch.manual_seed(gs)
    K = G.factory(a.col, a.rule)(ys, a.n, gs).run()
    v, g = (K.A[k].cpu().numpy() for k in ('v', 'ghi'))
    nd, ok, tr = K.ndy[K.yi].cpu().numpy(), K.log['ok'].astype(bool), K.log['tries']
    name, M = f'{a.col}-Ar_{a.rule}', []
    for r in range(len(v)):
        y, j, n = ys[r // a.n], r % a.n, int(nd[r]) * 24
        os.makedirs(f'{a.out}/{name}/{y}', exist_ok=True)
        f = f'{y}/{name}_{y}_s{a.seed}_{j:02d}.csv'
        t = (np.datetime64(f'{y}-01-01T00', 'h') + np.arange(n)).astype(str)
        with open(f'{a.out}/{name}/{f}', 'w') as fh:
            fh.write('time_utc,wind_ms,ghi_wm2\n')
            fh.writelines(f'{x},{b:.4f},{c:.3f}\n' for x, b, c in zip(t, v[r, :n], g[r, :n]))
        M.append(dict(file=f, source_year=y, seed=a.seed, sample=j, passed=bool(ok[r].all()),
                      blocks_not_passed=' '.join(str(b + 1) for b in np.where(~ok[r])[0]), tries_per_block=' '.join(map(str, tr[r]))))
    with open(f'{a.out}/{name}/manifest.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(M[0]))
        w.writeheader(), w.writerows(M)
    print('wrote', len(M), 'synthetic years to', f'{a.out}/{name}', 'passed', sum(m['passed'] for m in M))


if __name__ == '__main__':
    main()
