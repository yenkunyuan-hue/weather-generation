"""Time segments and how they are halved.
Levels (segment length in hours): 144 72 48 24 12 6 3; 48 = days 2-3 of a 3-day segment. Every split divides a wind mean or a solar energy
into two parts. Night: clear-sky GHI <= 20 W/m2. Training = 2005-2018, holdout = 2019-2020, evaluation = 2021-2025."""
import os

import numpy as np

CALM, NIGHT = 4.47, 20.                          # m/s, W/m2
KINDS = [144, 72, 48, 24, 12, 6, 3]
CONTEXT = [144, 72, 24, 12, 6, 3]                # levels a split network reads
# parent level, left and right child level, share of the left child in the length, depth
SPLITS = {'1': (144, 72, 72, .5, 1), '2a': (72, 24, 48, 1 / 3, 2), '2b': (48, 24, 24, .5, 2),
          '3': (24, 12, 12, .5, 3), '4': (12, 6, 6, .5, 4), '5': (6, 3, 3, .5, 5)}
N6 = 61                                          # 6-day segments of a year
MONTH = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 61])     # month blocks: first segment of each, end
NMONTH = 12

WEIGHTS = 'weights'
QUICK = bool(os.environ.get('WINDGEN_QUICK'))    # training scripts: a few steps only, output in weights/quick (to test an installation)


def out(name):
    """where a training script writes."""
    f = f'{WEIGHTS}/quick/{name}' if QUICK else f'{WEIGHTS}/{name}'
    os.makedirs(os.path.dirname(f), exist_ok=True)
    return f


def n_of(kind, H):
    return H // 72 if kind == 48 else H // kind


def children(s, i):
    """(level, index) of the left and the right child of parent i in split s."""
    if s == '2a':
        return (24, 3 * i), (48, i)
    if s == '2b':
        return (24, 3 * i + 1), (24, 3 * i + 2)
    _, ka, kb, _, _ = SPLITS[s]
    return (ka, 2 * i), (kb, 2 * i + 1)


def start_of(kind, i):
    return 72 * i + 24 if kind == 48 else kind * i


def trend_sign(m6):
    """+1 where the wind rises from the previous to the next segment, else -1 (no trend or at the ends: +1)."""
    d = np.r_[m6[1:], np.nan] - np.r_[np.nan, m6[:-1]]
    return np.where(np.isfinite(d) & (d != 0), np.sign(np.nan_to_num(d)), 1.)
