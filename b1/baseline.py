"""CE baselines on holdout: (1) marginal bins = ln 32 by construction; (2) table season x UTC slot x parent-wind tercile."""
import json

import numpy as np

from b1.core import NB, NS, SPL, start_of
from b1.prep import OUT, load

SEAS = np.array([0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 0])       # month index 0..11 -> DJF MAM JJA SON


def keys(q, s):
    kp = SPL[s][1]
    n = len(q['f'][s]['fw'])
    st0 = np.array([start_of(kp, i) for i in range(n)])
    mon = (q['t0'] + st0).astype('datetime64[M]').astype(np.int64) % 12
    return SEAS[mon], st0 % 24, q['h'][kp]['V'][:n]


def main():
    d = load()
    tr, ho = d['tr'], d['ho']
    R = {}
    for s in range(NS):
        for j, (ok, lab) in enumerate((('w_ok', 'bw'), ('k_ok', 'bk'))):
            cat = lambda seqs: [np.concatenate(x) for x in zip(*[(*keys(q, s), q['f'][s][lab], q['f'][s][ok]) for q in seqs])]
            se, hr, vp, y, m = cat(tr)
            e = np.quantile(vp[m], [1 / 3, 2 / 3])
            hrs = np.unique(hr)
            tab = np.full((4, 24, 3, NB), 0.5)
            np.add.at(tab, (se[m], hr[m], np.digitize(vp[m], e), y[m]), 1)
            P = tab / tab.sum(-1, keepdims=True)
            se, hr, vp, y, m = cat(ho)
            ce = -np.log(P[se[m], hr[m], np.digitize(vp[m], e), y[m]]).mean()
            R[f'{SPL[s][0]}_{"wk"[j]}'] = float(ce)
    R['ln32'] = float(np.log(NB))
    json.dump(R, open(f'{OUT}/baseline.json', 'w'), indent=1)
    print(json.dumps(R, indent=1))


if __name__ == '__main__':
    main()
