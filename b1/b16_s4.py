"""B16 S4 (control): 1 d -> 1 h diffusion from scratch, wind only. Conditions: daily means d-3..d+3, doy, UTC hour; no skeleton, state or A6.
Network = DF3's blocks (d 96, 6 blocks, band attention +-24 h), windows of 288 h starting at midnight; target v / daily mean - 1 (zero mean per
day), exactness = the current kind of step with 1-d blocks. Kasso 2005-2018, early stop on 2019-2020.
python -m b1.b16_s4        -> b1/out/b16/m/S4.pt / S4.json"""
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

import b1.b13_train as T
from b1.b16_lib import MD, VMIN, lock_v
from b1.df import DF, abar

dev = 'cuda'
SM = bool(os.environ.get('B16_SMOKE'))
CROP, MAXS, EVERY, PAT, LR = 288, (20 if SM else 12000), (10 if SM else 250), 2500, 2e-4
NC = 14 + 8


class S4(DF):
    """DF with 22 condition channels (7 daily means, 7 flags, doy / hour harmonics) and one output channel."""

    def __init__(self, d=96, nblk=6):
        super().__init__(d=d, nblk=nblk)
        self.stem = nn.Conv1d(1 + NC, d, 3, padding=1)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        nn.init.zeros_(self.out[1].weight), nn.init.zeros_(self.out[1].bias)

    def forward(self, x, t, cond):
        fr = torch.exp(-np.log(10000) * torch.arange(32, device=x.device) / 32)
        te = self.temb(torch.cat([torch.sin(1000 * t[:, None] * fr), torch.cos(1000 * t[:, None] * fr)], -1))
        c = torch.nn.functional.silu(te[:, None] + self.cemb(cond[:, 14:22].transpose(1, 2)))
        h = self.stem(torch.cat([x, cond], 1)).transpose(1, 2)
        for blk in self.blocks:
            h = blk(h, c)
        return self.out(h).transpose(1, 2)


def cond4(dm, nd, doya, hoda):
    """dm (B, D) daily means, nd (B,) known days, doya / hoda (B, 24 D) -> (B, NC, 24 D)."""
    B, D = dm.shape
    j = torch.arange(D, device=dm.device)[:, None] + torch.arange(-3, 4, device=dm.device)
    ok = ((j >= 0)[None] & (j[None] < nd[:, None, None])).float()
    X = (dm[:, j.clamp(0, D - 1)] - 5) / 3 * ok
    c = torch.cat([X, ok], -1).repeat_interleave(24, 1).transpose(1, 2)
    h = torch.stack([f(k * a) for a in (doya, hoda) for k in (1, 2) for f in (torch.sin, torch.cos)], 1)
    return torch.cat([c, h], 1)


def data(part):
    X, C, N = [], [], []
    for q in T.site_data('Kasso')[part]:
        h0 = (-int(np.datetime64(q['t0'], 'h').astype(int))) % 24
        H = (q['H'] - h0) // 24 * 24
        v, t = torch.tensor(q['v'][h0:h0 + H], dtype=torch.float32), lambda k: torch.tensor(q[k][h0:h0 + H], dtype=torch.float32)[None]
        dm = v.view(-1, 24).mean(1)
        X.append(v / dm.clamp_min(VMIN).repeat_interleave(24) - 1)
        C.append(cond4(dm[None], torch.tensor([len(dm)]), t('doya'), t('hoda'))[0]), N.append(H)
    return X, C, N


def loss4(net, x0, c):
    tt = torch.randint(0, 1000, (len(x0),), device=dev)
    t = (tt.float() + 1) / 1000
    ab = abar(t)[:, None, None]
    n = torch.randn_like(x0)
    snr = (ab / (1 - ab)).squeeze()
    e = ((net(ab.sqrt() * x0 + (1 - ab).sqrt() * n, t, c) - (ab.sqrt() * n - (1 - ab).sqrt() * x0)) ** 2).mean((1, 2))
    return (torch.clamp(snr, max=5.) / (snr + 1) * e).mean()


def crops(D, n, g, sd):
    X, C, N = D
    b = torch.randint(0, len(X), (n,), generator=g)
    s = [int(torch.randint(0, (N[k] - CROP) // 24 + 1, (1,), generator=g)) * 24 for k in b]
    return (torch.stack([X[k][a:a + CROP] for k, a in zip(b, s)])[:, None] / sd).to(dev), torch.stack([C[k][:, a:a + CROP] for k, a in zip(b, s)]).to(dev)


def train():
    f = f'{MD}/S4.pt'
    if os.path.exists(f):
        return
    os.makedirs(MD, exist_ok=True)
    t0 = time.time()
    tr, ho = data('tr'), data('ho')
    sd = float(torch.cat(tr[0]).std())
    torch.manual_seed(0)
    net = S4().to(dev)
    ema = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=.01)
    g = torch.Generator().manual_seed(0)
    hold = [crops(ho, 128, g, sd) for _ in range(4)]

    def hl():
        s = torch.get_rng_state(), torch.cuda.get_rng_state()
        torch.manual_seed(123)
        with torch.no_grad():
            r = float(np.mean([float(loss4(ema, *h)) for h in hold for _ in range(4)]))
        torch.set_rng_state(s[0]), torch.cuda.set_rng_state(s[1])
        return r
    best, bs, log, a = 1e9, 0, [], []
    for it in range(1, MAXS + 1):
        l = loss4(net, *crops(tr, 128, g, sd))
        opt.zero_grad(set_to_none=True), l.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.), opt.step()
        a.append(float(l.detach()))
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), net.parameters()):
                pe.lerp_(p, 1 - .995)
        if it % EVERY == 0:
            h = hl()
            log.append(dict(step=it, train=float(np.mean(a)), hold=h, sec=time.time() - t0)), a.clear()
            print('S4', log[-1], flush=True)
            if h < best:
                best, bs = h, it
                torch.save(dict(net=ema.state_dict(), sd=sd, step=it), f + '.tmp')
            if it - bs >= PAT:
                break
    json.dump(dict(best=best, step=bs, params=sum(p.numel() for p in net.parameters()), crop=CROP, sd=sd, log=log, sec=time.time() - t0), open(f'{MD}/S4.json', 'w'), indent=1)
    os.replace(f + '.tmp', f)


def load4():
    ck = torch.load(f'{MD}/S4.pt', map_location=dev, weights_only=False)
    n = S4().to(dev)
    n.load_state_dict(ck['net'])
    return n.eval(), ck['sd']


@torch.no_grad()
def sample4(net, sd, cond, dm, x, steps=100, x0k=None, n0=0):
    """dm (B, D) -> v (B, 24 D), x0. x (B, 1, 24 D)."""
    ts, r = torch.linspace(1, 0, steps + 1, device=dev), dm.repeat_interleave(24, 1)
    for n in range(steps):
        t, tn = ts[n], ts[n + 1]
        ab = abar(t.clamp(min=1e-3))
        x0 = ab.sqrt() * x - (1 - ab).sqrt() * net(x, t.expand(len(x)), cond)
        v = lock_v(r * (1 + x0[:, 0] * sd), r, 24, 0, n0)
        x0 = ((v / r.clamp_min(VMIN) - 1).clamp(-1, 20) / sd)[:, None]
        if x0k is not None:
            x0[..., :x0k.shape[-1]] = x0k
        if tn <= 0:
            return v, x0
        abn = abar(tn)
        x = abn.sqrt() * x0 + (1 - abn).sqrt() * (x - ab.sqrt() * x0) / (1 - ab).sqrt()


def o1(path):
    import b1.b15_gen as GEN
    from b1.b16_o1 import SK
    net, sd = load4()
    ys, ns, _ = SK['o1']
    Y_ = GEN.all_years()
    q_ = [Y_[y] for y in ys for _ in range(ns)]
    t = lambda f: torch.tensor(np.stack([f(q) for q in q_]), dtype=torch.float32, device=dev)
    dm, do, ho = t(lambda q: q['h'][24]['V'][:366]), t(lambda q: q['doya'][:8784]), t(lambda q: q['hoda'][:8784])
    nd = torch.tensor([q['ndays'] for q in q_], device=dev)
    g, V = torch.Generator(device=dev).manual_seed(16), []
    for a in range(0, len(q_), 8):
        s = slice(a, a + 8)
        x = torch.randn(len(dm[s]), 2, 8784, device=dev, generator=g)[:, :1]
        V.append(sample4(net, sd, cond4(dm[s], nd[s], do[s], ho[s]), dm[s], x)[0].cpu().numpy())
    v = np.concatenate(V)
    V3 = v.reshape(len(v), -1, 3).mean(-1)
    np.savez(path + '.tmp.npz', v=v, V3=V3, c3=(V3 < 4.47).astype(np.int8), dead=np.zeros((len(v), 3)), years=np.array(ys), nsamp=ns)
    os.replace(path + '.tmp.npz', path)


if __name__ == '__main__':
    train()
