"""Tokens and the token network. A value is sorted into one of 32 coarse bins and one of 32 fine bins inside it (quantiles of the training
years); the network gives probabilities for the coarse bin and, given that, for the fine bin. A drawn token stands for the middle of its bin."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NB = 32


class Bins:
    def __init__(self, e, fe):
        self.e, self.fe = e, fe

    @classmethod
    def fit(cls, x):
        x = np.sort(x)
        b = cls(np.quantile(x, np.linspace(0, 1, NB + 1)), np.zeros((NB, NB + 1)))
        c = b.coarse(x)
        for k in range(NB):
            xs = x[c == k]
            b.fe[k] = np.quantile(xs, np.linspace(0, 1, NB + 1)) if len(xs) else np.full(NB + 1, b.e[k])
        return b

    def coarse(self, x):
        return np.clip(np.searchsorted(self.e[1:-1], x, side='right'), 0, NB - 1)

    def index(self, x):
        """coarse and fine bin of every value."""
        c, f = self.coarse(x), np.zeros(len(x), np.int64)
        for k in np.unique(c):
            m = c == k
            f[m] = np.clip(np.searchsorted(self.fe[k][1:-1], x[m], side='right'), 0, NB - 1)
        return c, f

    def middle(self, dev, dtype=torch.float32):
        return torch.tensor((self.fe[:, :-1] + self.fe[:, 1:]) / 2, dtype=dtype, device=dev)


class Block(nn.Module):
    """Transformer block, conditioned through adaptive layer norm."""

    def __init__(self, d, h, p):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d, elementwise_affine=False), nn.LayerNorm(d, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(p), nn.Linear(4 * d, d))
        self.ada = nn.Linear(d, 6 * d)
        nn.init.zeros_(self.ada.weight), nn.init.zeros_(self.ada.bias)
        self.drop = nn.Dropout(p)

    def forward(self, x, c, mask):
        a1, s1, g1, a2, s2, g2 = self.ada(c)[:, None].chunk(6, -1)
        h = self.ln1(x) * (1 + s1) + a1
        x = x + (1 + g1) * self.drop(self.attn(h, h, h, key_padding_mask=mask, need_weights=False)[0])
        h = self.ln2(x) * (1 + s2) + a2
        return x + (1 + g2) * self.drop(self.mlp(h))


class TokenNet(nn.Module):
    def __init__(self, feat, nroles, ntypes, ncond, d, heads, nblk, p):
        super().__init__()
        self.inp = nn.Linear(feat, d)
        self.role = nn.Embedding(nroles, d)
        self.cin = nn.Sequential(nn.Linear(ncond, d), nn.SiLU(), nn.Linear(d, d))
        self.e_type = nn.Embedding(ntypes, d)
        self.blocks = nn.ModuleList([Block(d, heads, p) for _ in range(nblk)])
        self.ln = nn.LayerNorm(d)
        self.head_c = nn.Linear(d, NB)
        self.e_c = nn.Embedding(NB, d)
        self.head_f = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, NB))

    def encode(self, h, c, mask):
        for blk in self.blocks:
            h = blk(h, c, mask)
        return self.ln(h[:, 0])

    def fine(self, hq, cbin):
        return self.head_f(hq + self.e_c(cbin))


def draw(net, hq, gen, sign=False):
    """coarse, then fine bin, one per row. sign: a yes / no token (coarse bins 0 and 1 only) -> fine None."""
    lc = net.head_c(hq)
    if sign:
        lc = lc.masked_fill(torch.arange(NB, device=lc.device)[None] >= 2, -1e9)
    c = torch.multinomial(torch.softmax(lc, -1), 1, generator=gen).squeeze(1)
    if sign:
        return c, None
    return c, torch.multinomial(torch.softmax(net.fine(hq, c), -1), 1, generator=gen).squeeze(1)


def cross_entropy(lc, lf, c, f):
    """coarse and fine part, number of fine targets (fine = -100: none)."""
    m = f >= 0
    return F.cross_entropy(lc, c), F.cross_entropy(lf[m], f[m]) if m.any() else torch.zeros((), device=lc.device), int(m.sum())
