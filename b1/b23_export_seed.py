"""Export (CPU) of every F-eL + A_r sample under R-tail, sampling seeds 1-3, one sub-folder per seed. python -m b1.b23_export_seed
-> b1/out/b23/export/F-eL-Ar_R-tail/seedS/YEAR/*.csv (time_utc, wind_ms, ghi_wm2) + manifest.csv (passed = all 12 month blocks passed)"""
import csv
import json
import os

import numpy as np

from b1.b15_check import years
from b1.b23_met import O

ED = f'{O}/export/F-eL-Ar_R-tail'


def main():
    _, Q = years()
    M = []
    for s in (1, 2, 3):
        for p in 'ab':
            nm = f'F-eL_rtail_s{s}{p}'
            Z0, J = np.load(f'{O}/gen/{nm}.npz'), json.load(open(f'{O}/gen/{nm}.json'))
            Z = {k: Z0[k] for k in ('v', 'ghi', 'L_ok', 'L_tries')}
            ns = J['nsamp']
            for i, y in enumerate(J['years']):
                n = Q[y]['ndays'] * 24
                t = (np.datetime64(f'{y}-01-01T00', 'h') + np.arange(n)).astype(str)
                os.makedirs(f'{ED}/seed{s}/{y}', exist_ok=True)
                for j in range(ns):
                    r, k = i * ns + j, j + (8 if p == 'b' else 0)
                    f = f'seed{s}/{y}/F-eL-Ar_R-tail_{y}_s{s}_{k:02d}.csv'
                    with open(f'{ED}/{f}', 'w') as fh:
                        fh.write('time_utc,wind_ms,ghi_wm2\n')
                        fh.write('\n'.join(f'{a},{b:.4f},{c:.3f}' for a, b, c in zip(t, Z['v'][r, :n], Z['ghi'][r, :n])) + '\n')
                    M.append(dict(file=f, source_year=y, seed=s, sample=k, batch_file=f'{nm}.npz', batch_row=r, gseed=J['gseed'], passed=bool(Z['L_ok'][r].all()),
                                  blocks_not_passed=' '.join(str(b + 1) for b in np.where(~Z['L_ok'][r].astype(bool))[0]),
                                  tries_per_block=' '.join(str(int(a)) for a in Z['L_tries'][r])))
            print(nm, len(M), flush=True)
    with open(f'{ED}/manifest.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(M[0]))
        w.writeheader(), w.writerows(M)


if __name__ == '__main__':
    main()
