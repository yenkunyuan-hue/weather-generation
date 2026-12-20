"""The Kasso data: 2005-2018 (training) in 6 phases and by calendar year, 2019-2020 (holdout), 2021-2025 (evaluation), with the segment values
of every level and the training-year normalisers. Shipped as b1/out/b4prep.pkl.gz; unpacked on first use."""
import gzip
import os
import pickle
import shutil

from b1.prep import OUT


def load():
    f = f'{OUT}/b4prep.pkl'
    if not os.path.exists(f):
        tmp = f'{f}.{os.getpid()}'
        with gzip.open(f'{f}.gz', 'rb') as a, open(tmp, 'wb') as b:
            shutil.copyfileobj(a, b)
        os.replace(tmp, f)
    return pickle.load(open(f, 'rb'))
