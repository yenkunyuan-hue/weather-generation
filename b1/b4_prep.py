"""B4 data: B3 prep + calendar-year sequences of the train years (< 2019) and holdout years (2019-2020),
score thresholds (both versions, fit on the train hours), jump bounds D_K (train hours). Cached."""
import gzip
import os
import pickle
import shutil

import numpy as np

from b1.b2core import b2_real
from b1.b3_prep import load as load3
from b1.b3core import b3_real
from b1.b4core import fit_score
from b1.core import Series
from b1.prep import OUT, eval_seq


def load(cache=True):
    f = f'{OUT}/b4prep.pkl'
    if cache and not os.path.exists(f) and os.path.exists(f'{f}.gz'):          # repository: shipped compressed, unpacked on first use
        tmp = f'{f}.{os.getpid()}'
        with gzip.open(f'{f}.gz', 'rb') as a, open(tmp, 'wb') as b:
            shutil.copyfileobj(a, b)
        os.replace(tmp, f)
    if cache and os.path.exists(f):
        return pickle.load(open(f, 'rb'))
    d = load3()
    S = Series()
    y0 = int(str(S.t0.astype('datetime64[Y]'))) + (0 if str(S.t0)[5:10] == '01-01' else 1)
    yrs = {}
    for Y in range(y0, 2021):
        q = eval_seq(S, Y, d['st'])
        b2_real(q, 'B')
        b3_real(q)
        yrs[Y] = q
    d['yr_tr'] = [yrs[Y] for Y in range(y0, 2019)]
    d['yr_ho'] = [yrs[2019], yrs[2020]]
    d['yr_tr_years'] = list(range(y0, 2019))
    v = d['tr'][0]['v']
    d['sc'] = fit_score(v)
    h = d['tr'][0]['h']
    d['Dl'] = {K: float(np.abs(np.diff(h[K]['V'])).max()) for K in (24, 12, 6, 3)}
    tmp = f'{f}.{os.getpid()}'
    pickle.dump(d, open(tmp, 'wb'))
    os.replace(tmp, f)
    return d


if __name__ == '__main__':
    d = load(cache=False)
    print('train years', d['yr_tr_years'][0], '-', d['yr_tr_years'][-1], 'score', {k: d['sc'][k] for k in ('t4', 't1', 'nbins')},
          'D', d['Dl'])
