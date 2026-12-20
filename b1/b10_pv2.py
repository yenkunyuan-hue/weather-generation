"""Distribution of the number of low 3-h segments of a day and of its last state, from the low / high chain of the state layer."""

import numpy as np


NC = 9
# ------------------------------------------------------------------ p_V chain inside a day
def chain_counts(p1, c0):
    """p1 (8, 2): p(c_j = 1 | c_{j-1}). A[n, c_last] = P(exactly n lows and last state c_last | c0)."""
    a = np.zeros((NC, 2))
    a[0, c0] = 1.
    for j in range(8):
        na = np.zeros_like(a)
        for c in (0, 1):
            na[1:, 1] += a[:-1, c] * p1[j, c]
            na[:, 0] += a[:, c] * (1 - p1[j, c])
        a = na
    return a
