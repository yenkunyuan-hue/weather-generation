"""Which counts n_L of low 3-h segments a daily mean allows. With net = 8 (m_d - 4.47): n_L = 0 needs net >= 0; n_L = 8 needs
0 < -net <= 8 DM; 0 < n_L < 8 needs -net < DM n_L."""

import numpy as np
import torch

from b1.b10core import U


# ------------------------------------------------------------------ feasibility
def feas_k(m, DM):
    """m (...,) day means -> (..., 9) bool: n_L = k allowed."""
    net = 8 * (np.asarray(m, float) - U)
    k = np.arange(9)
    out = (-net[..., None] < DM * k) & (k > 0) & (k < 8)
    out[..., 0] = net >= 0
    out[..., 8] = (-net > 0) & (-net <= 8 * DM)
    return out


def feas_k_t(m, DM):
    net = 8 * (m - U)
    k = torch.arange(9, device=m.device)
    out = (-net[..., None] < DM * k) & (k > 0) & (k < 8)
    out[..., 0] = net >= 0
    out[..., 8] = (-net > 0) & (-net <= 8 * DM)
    return out
# ------------------------------------------------------------------ the mixin
