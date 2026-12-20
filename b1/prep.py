"""shared data preparation (cached): train seqs (6 phases, < 2019), holdout seqs (6 phases, 2019-2020), eval years."""
import os
import pickle

import numpy as np

from b1.core import HOLD_END, TRAIN_END, Series, add_derived, fit_stats, make_seq, train_seqs

OUT = 'b1/out'
EVAL_YEARS = (2021, 2022, 2023, 2024, 2025)


def eval_seq(S, Y, st):
    q = make_seq(S, f'{Y}-01-01T00', 366, pad=True)
    q['ndays'] = 366 if Y % 4 == 0 else 365
    add_derived(q, st)
    return q


def load(cache=True):
    os.makedirs(OUT, exist_ok=True)
    f = f'{OUT}/prep.pkl'
    if cache and os.path.exists(f):
        return pickle.load(open(f, 'rb'))
    S = Series()
    tr = train_seqs(S, TRAIN_END)
    ho = train_seqs(S, HOLD_END, start='2019-01-01T00')
    st = fit_stats(tr)
    for q in ho:
        add_derived(q, st)
    ev = {Y: eval_seq(S, Y, st) for Y in EVAL_YEARS}
    d = dict(tr=tr, ho=ho, st=st, ev=ev)
    tmp = f'{f}.{os.getpid()}'
    pickle.dump(d, open(tmp, 'wb'))
    os.replace(tmp, f)
    return d


if __name__ == '__main__':
    d = load(cache=False)
    print('train seqs', [q['H'] // 24 for q in d['tr']], 'holdout', [q['H'] // 24 for q in d['ho']])
