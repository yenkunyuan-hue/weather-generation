"""Single hours inside the 3-h means. A smooth cubic line f runs through the 3-h means without changing them; the diffusion network draws what
is left: wind r = v / V3 - f / V3, solar dk = k / k3 - 1. A_r = RMS of r over 6 h (one input channel); A_I = the same of the line itself.
Network: 1-D ConvNeXt blocks, every second one with attention within +-24 h; v-prediction, cosine schedule."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.interpolate import CubicSpline

from windgen.inputs import AMP_EPS

NCOND, VMIN = 31, .1


# ------------------------------------------------------------------ the smooth line
def interp_means(x):
    """x (..., N) 3-h means -> (..., 3 N) hourly values of a cubic line whose 3-h means are exactly x."""
    x = np.asarray(x, dtype=np.float64)
    t = np.arange(x.shape[-1] + 1) * 3
    S = np.concatenate([np.zeros(x.shape[:-1] + (1,)), np.cumsum(x, -1) * 3], -1)
    return np.diff(CubicSpline(t, S, axis=-1)(np.arange(x.shape[-1] * 3 + 1)), axis=-1)


def relative_line(f, V3):
    """g = f / V3 - 1 (torch or numpy); V3 repeated to hours."""
    return f / (V3.clamp_min(VMIN) if torch.is_tensor(f) else np.maximum(V3, VMIN)) - 1


def line_channel(f):
    return (f - 5) / 3


def line_variation(X3, i, norm, back=48):
    """X3 (B, k) known 3-h means -> normalised A_I of 6-h block i (the line from `back` blocks earlier on is enough)."""
    k0 = max(0, 2 * i - back)
    x = X3[:, k0:].double().cpu().numpy()
    g = relative_line(interp_means(x), np.repeat(x, 3, axis=1))
    a = 6 * i - 3 * k0
    return torch.tensor(log_norm(np.sqrt((g[:, a:a + 6] ** 2).mean(1)), norm), dtype=torch.float32, device=X3.device)


def log_norm(x, norm):
    return (np.log(np.asarray(x) + AMP_EPS) - norm[0]) / norm[1]


# ------------------------------------------------------------------ conditions and targets
def hourly_cond(ts, cs, amp_norm):
    """ts.hk, doya, hoda, knob, A6; cs (B, H) -> (B, 32, H): 24 / 12 / 6 / 3-h means, k and unevenness, season and hour, 24-day statistics, night, amplitude."""
    hk, H = ts.hk, cs.shape[1]
    ch = []
    for K in (24, 12, 6, 3):
        X = hk[K][:, :H // K]
        V, E, Ecs, dw, dk = X.unbind(-1)
        k = torch.where(Ecs > 0, E / Ecs.clamp_min(1e-6), torch.zeros_like(E))
        for y in ((V - 5) / 3, k, 4 * dw, 4 * dk):
            ch.append(y.repeat_interleave(K, 1))
    for a in (ts.doya[:, :H], ts.hoda[:, :H]):
        ch += [torch.sin(a), torch.cos(a), torch.sin(2 * a), torch.cos(2 * a)]
    kn = ts.knob[:, :H // 144].repeat_interleave(144, 1)
    ch += list(kn.unbind(-1))
    ch.append((cs <= 0).float())
    ch.append(((torch.log(ts.A6 + AMP_EPS) - amp_norm[0]) / amp_norm[1]).repeat_interleave(6, 1)[:, :H])
    return torch.stack(ch, 1)


def targets(v, ghi, cs, V3, E3, Ecs3):
    """numpy, hourly -> d (wind), dk (k) relative deviations within 3 h segments."""
    v3 = np.repeat(V3, 3)
    d = np.where(v3 > 0, v / np.where(v3 > 0, v3, 1) - 1, 0.)
    k3 = np.repeat(np.where(Ecs3 > 0, E3 / np.where(Ecs3 > 0, Ecs3, 1), 0.), 3)
    k = np.where(cs > 0, ghi / np.where(cs > 0, cs, 1), 0.)
    dk = np.where((cs > 0) & (k3 > 0), k / np.where(k3 > 0, k3, 1) - 1, 0.)
    return d, dk


def project(r, g, dk, cs):
    """(B, H) -> wind deviation g + r with zero mean in every 3 h and >= -1 (v >= 0), solar deviation with zero energy in every 3 h."""
    B, H = r.shape
    R = r.view(B, -1, 3)
    R = R - R.mean(-1, keepdim=True)
    D = g.view(B, -1, 3) + R
    m = D.amin(-1, keepdim=True)
    D = D * torch.where(m < -1, -1 / m, torch.ones_like(m))
    W = cs.view(B, -1, 3)
    day = (W > 0).float()
    K = dk.view(B, -1, 3) * day
    K = (K - (K * W).sum(-1, keepdim=True) / W.sum(-1, keepdim=True).clamp_min(1e-6)) * day
    m = torch.where(day > 0, K, torch.zeros_like(K)).amin(-1, keepdim=True)
    K = K * torch.where(m < -1, -1 / m.clamp(max=-1e-6), torch.ones_like(m))
    return D.reshape(B, H), K.reshape(B, H)


# ------------------------------------------------------------------ network
def rope(x, pos):
    """x (..., T, dh) with pos (T,)."""
    dh = x.shape[-1]
    fr = 1.0 / (10000 ** (torch.arange(0, dh, 2, device=x.device).float() / dh))
    a = pos.float()[:, None] * fr[None]
    c, s = torch.cos(a), torch.sin(a)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)


class BandAttn(nn.Module):
    def __init__(self, d, heads=4, W=24):
        super().__init__()
        self.h, self.W = heads, W
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)

    def forward(self, x):                       # x (B, T, d)
        B, T, d = x.shape
        W, h = self.W, self.h
        Tp = (T + W - 1) // W * W
        q, k, v = self.qkv(F.pad(x, (0, 0, 0, Tp - T))).view(B, Tp, 3, h, d // h).permute(2, 0, 3, 1, 4)
        pos = torch.arange(Tp, device=x.device)
        q, k = rope(q, pos), rope(k, pos)
        nb = Tp // W
        qb = q.reshape(B, h, nb, W, -1)

        def nbr(z):
            z = z.reshape(B, h, nb, W, -1)
            zp = F.pad(z, (0, 0, 0, 0, 1, 1))
            return torch.cat([zp[:, :, :-2], zp[:, :, 1:-1], zp[:, :, 2:]], 3)
        kb, vb = nbr(k), nbr(v)
        qi = torch.arange(nb, device=x.device)[:, None, None] * W + torch.arange(W, device=x.device)[None, :, None]
        ki = (torch.arange(nb, device=x.device)[:, None, None] - 1) * W + torch.arange(3 * W, device=x.device)[None, None]
        m = ((qi - ki).abs() <= W) & (ki >= 0) & (ki < T)
        o = F.scaled_dot_product_attention(qb, kb, vb, attn_mask=m[None, None])
        o = o.reshape(B, h, Tp, -1).transpose(1, 2).reshape(B, Tp, d)[:, :T]
        return self.o(o)


class CNBlock(nn.Module):
    def __init__(self, d, attn=False):
        super().__init__()
        self.dw = nn.Conv1d(d, d, 7, padding=3, groups=d)
        self.ln = nn.LayerNorm(d, elementwise_affine=False)
        self.pw = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.ada = nn.Linear(d, 3 * d)
        nn.init.zeros_(self.ada.weight), nn.init.zeros_(self.ada.bias)
        self.attn = BandAttn(d) if attn else None
        if attn:
            self.ln2 = nn.LayerNorm(d, elementwise_affine=False)
            self.ada2 = nn.Linear(d, 3 * d)
            nn.init.zeros_(self.ada2.weight), nn.init.zeros_(self.ada2.bias)

    def forward(self, x, c):                    # x (B, T, d), c (B, T, d)
        a, s, g = self.ada(c).chunk(3, -1)
        h = self.dw(x.transpose(1, 2)).transpose(1, 2)
        x = x + (1 + g) * self.pw(self.ln(h) * (1 + s) + a)
        if self.attn is not None:
            a, s, g = self.ada2(c).chunk(3, -1)
            x = x + (1 + g) * self.attn(self.ln2(x) * (1 + s) + a)
        return x


class HourlyNet(nn.Module):
    """line: with the channel of the smooth line (only the starting network of the training goes without)."""

    def __init__(self, line=True, d=96, nblk=6):
        super().__init__()
        self.stem = nn.Conv1d(2 + NCOND + 1 + line, d, 3, padding=1)
        self.temb = nn.Sequential(nn.Linear(64, d), nn.SiLU(), nn.Linear(d, d))
        self.cemb = nn.Linear(9, d)
        self.blocks = nn.ModuleList([CNBlock(d, attn=(n % 2 == 1)) for n in range(nblk)])
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))
        nn.init.zeros_(self.out[1].weight), nn.init.zeros_(self.out[1].bias)
        self.e_site = nn.Embedding(1, d)
        nn.init.zeros_(self.e_site.weight)

    def forward(self, x, t, cond):
        """x (B, 2, H), t (B,) in [0, 1), cond (B, 32 or 33, H)."""
        fr = torch.exp(-math.log(10000) * torch.arange(32, device=x.device) / 32)
        te = self.temb(torch.cat([torch.sin(1000 * t[:, None] * fr), torch.cos(1000 * t[:, None] * fr)], -1))
        one = torch.zeros(len(x), dtype=torch.long, device=x.device)
        c = F.silu(te[:, None] + self.cemb(torch.cat([cond[:, 16:24], cond[:, NCOND:NCOND + 1]], 1).transpose(1, 2)) + self.e_site(one)[:, None])
        h = self.stem(torch.cat([x, cond], 1)).transpose(1, 2)
        for blk in self.blocks:
            h = blk(h, c)
        return self.out(h).transpose(1, 2)


def load_net(path, dev='cuda'):
    """-> network, units of r and dk."""
    ck = torch.load(path, map_location=dev)
    net = HourlyNet().to(dev)
    net.load_state_dict(ck['net'])
    return net.eval(), ck['sd']


def abar(t):
    """cosine schedule, t in [0, 1]."""
    s = 0.008
    return (torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2 / math.cos(s / (1 + s) * math.pi / 2) ** 2).clamp(1e-5, 0.9999)


@torch.no_grad()
def sample(net, cond, cs, sd, g, x, steps, held=None):
    """x: noise (B, 2, H); g: the relative line; held (B, 2, n): accepted values of the first n hours, kept in every step. -> g + r, dk."""
    B = cond.shape[0]
    ts = torch.linspace(1, 0, steps + 1, device=cond.device)
    day = (cs > 0).float()
    for n in range(steps):
        t, tn = ts[n], ts[n + 1]
        ab, abn = abar(t.clamp(min=1e-3)), (abar(tn) if tn > 0 else torch.tensor(1.0, device=cond.device))
        o = net(x, t.expand(B), cond)
        x0 = ab.sqrt() * x - (1 - ab).sqrt() * o
        D, dk = project(x0[:, 0] * sd[0], g, x0[:, 1] * sd[1] * day, cs)
        x0 = torch.stack([(D - g) / sd[0], dk / sd[1]], 1)
        if held is not None:
            x0[..., :held.shape[-1]] = held
        if tn <= 0:
            break
        eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
        x = abn.sqrt() * x0 + (1 - abn).clamp_min(0).sqrt() * eps
    return g + x0[:, 0] * sd[0], x0[:, 1] * sd[1] * day
