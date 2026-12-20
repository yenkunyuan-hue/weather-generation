"""B2 data: round-1 prep + budget tokens, A6, two-step bins (cached)."""
import os
import pickle

from b1.b2core import a6_stats, b2_real, fit_bins2
from b1.prep import OUT, load as load1


def load(cache=True):
    f = f'{OUT}/b2prep.pkl'
    if cache and os.path.exists(f):
        return pickle.load(open(f, 'rb'))
    d = load1()
    for q in d['tr'] + d['ho'] + list(d['ev'].values()):
        b2_real(q, 'B')
    d['bins'] = fit_bins2(d['tr'], 'B')
    d['a6'] = a6_stats(d['tr'])
    tmp = f'{f}.{os.getpid()}'
    pickle.dump(d, open(tmp, 'wb'))
    os.replace(tmp, f)
    return d
