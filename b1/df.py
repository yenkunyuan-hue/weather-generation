"""B1-DF: 1 h texture inside a fixed 3 h skeleton. Local ops only (ConvNeXt-1D + band attention +-24 h, RoPE)."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NCOND = 31


def hourly_cond(hk, doya, hoda, knob, cs):
    """torch. hk: dict kind -> (B, N, 5); doya, hoda (B, H); knob (B, N6, 6) normalized; cs (B, H).
    -> (B, NCOND, H). Channels: per level 24/12/6/3: Vz, k, 4dw, 4dk; doy/hour harmonics; knob; night."""
    B, H = doya.shape
    ch = []
    for K in (24, 12, 6, 3):
        X = hk[K][:, :H // K]
        V, E, Ecs, dw, dk = X.unbind(-1)
        k = torch.where(Ecs > 0, E / Ecs.clamp_min(1e-6), torch.zeros_like(E))
        for y in ((V - 5) / 3, k, 4 * dw, 4 * dk):
            ch.append(y.repeat_interleave(K, 1))
    for a in (doya, hoda):
        ch += [torch.sin(a), torch.cos(a), torch.sin(2 * a), torch.cos(2 * a)]
    kn = knob[:, :H // 144].repeat_interleave(144, 1)
    ch += list(kn.unbind(-1))
    ch.append((cs <= 0).float())
    return torch.stack(ch, 1)


def targets(v, ghi, cs, V3, E3, Ecs3):
    """numpy, hourly -> d (wind), dk (k) relative deviations within 3 h segments."""
    v3 = np.repeat(V3, 3)
    d = np.where(v3 > 0, v / np.where(v3 > 0, v3, 1) - 1, 0.)
    k3 = np.repeat(np.where(Ecs3 > 0, E3 / np.where(Ecs3 > 0, Ecs3, 1), 0.), 3)
    k = np.where(cs > 0, ghi / np.where(cs > 0, cs, 1), 0.)
    dk = np.where((cs > 0) & (k3 > 0), k / np.where(k3 > 0, k3, 1) - 1, 0.)
    return d, dk


def project(d, dk, cs):
    """torch (B, H) unnormalized: 3 h de-mean (k: cs-weighted, day hours only), then scale so that min >= -1."""
    B, H = d.shape
    D = d.view(B, -1, 3)
    D = D - D.mean(-1, keepdim=True)
    m = D.amin(-1, keepdim=True)
    D = D * torch.where(m < -1, -1 / m, torch.ones_like(m))
    W = cs.view(B, -1, 3)
    day = (W > 0).float()
    K = dk.view(B, -1, 3) * day
    K = (K - (K * W).sum(-1, keepdim=True) / W.sum(-1, keepdim=True).clamp_min(1e-6)) * day
    m = torch.where(day > 0, K, torch.zeros_like(K)).amin(-1, keepdim=True)
    K = K * torch.where(m < -1, -1 / m.clamp(max=-1e-6), torch.ones_like(m))
    return D.reshape(B, H), K.reshape(B, H)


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


class DF(nn.Module):
    def __init__(self, d=96, nblk=6):
        super().__init__()
        self.stem = nn.Conv1d(2 + NCOND, d, 3, padding=1)
        self.temb = nn.Sequential(nn.Linear(64, d), nn.SiLU(), nn.Linear(d, d))
        self.cemb = nn.Linear(8, d)
        self.blocks = nn.ModuleList([CNBlock(d, attn=(n % 2 == 1)) for n in range(nblk)])
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))
        nn.init.zeros_(self.out[1].weight), nn.init.zeros_(self.out[1].bias)

    def forward(self, x, t, cond):              # x (B, 2, T), t (B,) in [0, 1), cond (B, NCOND, T)
        fr = torch.exp(-math.log(10000) * torch.arange(32, device=x.device) / 32)
        te = self.temb(torch.cat([torch.sin(1000 * t[:, None] * fr), torch.cos(1000 * t[:, None] * fr)], -1))
        c = F.silu(te[:, None] + self.cemb(cond[:, 16:24].transpose(1, 2)))     # t + doy + hour
        h = self.stem(torch.cat([x, cond], 1)).transpose(1, 2)
        for blk in self.blocks:
            h = blk(h, c)
        return self.out(h).transpose(1, 2)


def abar(t):
    """cosine schedule, t in [0, 1]."""
    s = 0.008
    return (torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2 / math.cos(s / (1 + s) * math.pi / 2) ** 2).clamp(1e-5, 0.9999)


def loss_fn(net, x0, cond, kmask, gamma=5.0):
    B = x0.shape[0]
    tt = torch.randint(0, 1000, (B,), device=x0.device)
    t = (tt.float() + 1) / 1000
    ab = abar(t)[:, None, None]
    n = torch.randn_like(x0)
    xt = ab.sqrt() * x0 + (1 - ab).sqrt() * n
    vt = ab.sqrt() * n - (1 - ab).sqrt() * x0
    snr = (ab / (1 - ab)).squeeze()
    w = torch.clamp(snr, max=gamma) / (snr + 1)
    pred = net(xt, t, cond)
    m = torch.stack([torch.ones_like(kmask), kmask], 1)
    e = ((pred - vt) ** 2 * m).sum((1, 2)) / m.sum((1, 2))
    return (w * e).mean()


@torch.no_grad()
def sample(net, cond, cs, sd, steps=100, eta=0.0, gen=None):
    """cond (B, NCOND, H), cs (B, H) night-masked; sd = (sd_d, sd_dk). Returns d, dk (B, H) projected."""
    B, _, H = cond.shape
    x = torch.randn(B, 2, H, device=cond.device, generator=gen)
    ts = torch.linspace(1, 0, steps + 1, device=cond.device)
    day = (cs > 0).float()
    for n in range(steps):
        t, tn = ts[n], ts[n + 1]
        ab, abn = abar(t.clamp(min=1e-3)), (abar(tn) if tn > 0 else torch.tensor(1.0, device=cond.device))
        v = net(x, t.expand(B), cond)
        x0 = ab.sqrt() * x - (1 - ab).sqrt() * v
        d, dk = project(x0[:, 0] * sd[0], x0[:, 1] * sd[1] * day, cs)
        x0 = torch.stack([d / sd[0], dk / sd[1]], 1)
        if tn <= 0:
            x = x0
            break
        eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
        sig = eta * ((1 - abn) / (1 - ab) * (1 - ab / abn)).sqrt()
        x = abn.sqrt() * x0 + (1 - abn - sig ** 2).clamp_min(0).sqrt() * eps + sig * torch.randn(x.shape, device=x.device, generator=gen)
    return x[:, 0] * sd[0], x[:, 1] * sd[1] * day
