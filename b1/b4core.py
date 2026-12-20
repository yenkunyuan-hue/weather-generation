"""Month blocks: 5 consecutive 6-d segments (the last one 6), 12 per year; SU = calm-hour unit (1/4 h)."""

import numpy as np


BSEG = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 61])
NBLK = 12
SU = 4                                   # score unit: 1/4 calm hour; a 3 h segment scores 0..12
# ---------------------------------------------------------------- blocks
# ---------------------------------------------------------------- log-domain convolution
