"""Run-length helper of the state layer (previous state and length of the current run)."""

import numpy as np


DCAP = 48


# ------------------------------------------------------------------ features


def cd_of(c, c_init=0, d_init=1):
    """previous state (c_{j-1}, d_{j-1}) for each j."""
    n = len(c)
    cp, dp = np.zeros(n, int), np.zeros(n, int)
    pc, pd = c_init, d_init
    for j in range(n):
        cp[j], dp[j] = pc, pd
        pd = min(pd + 1, DCAP) if c[j] == pc else 1
        pc = c[j]
    return cp, dp
# ------------------------------------------------------------------ month decision
