"""B15 supplement 2, section 3b: TopJ-ctx. The previous segment's 6 daily means (log, minus the segment's own log mean) enter only
through a cross attention of the current segment's 6 day positions, logit bias b(head, D) with D = 1..11 days (free numbers, start 0),
output x tanh(g), g start 0. Everything else as TopJ. 25 % of the training examples read a previous segment drawn by the model itself
(redrawn every 500 steps).
Token slot 10 (the old input) is always masked for the trunk and only carries the 6 numbers + a valid flag.

python -m b1.b15r_ctx train K|A SEED     -> b1/out/b15r/m/J_{K|A}_s{SEED}.pt / .json   (data, budgets, early stop: b15_train)
python -m b1.b15r_ctx report             -> b1/out/b15r/ctx.json
"""
import json
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

import b1.b15_train as T
import b1.b15core as C
from b1.b15core import JT, RJ, SiteTop, build_J, shape_decode, solve_log
from b1.prep import OUT

RD = f'{OUT}/b15r' + ('/smk' if os.environ.get('B15_SMOKE') else '')
MDIR = f'{RD}/m'
PGEN, REFRESH = .25, 500


def ctx_input(d):
    l = torch.log(d.clamp_min(.05))
    return l - l.mean(-1, keepdim=True)


def build_Jc(S, b, j, n_of_b, tau, k, calm, keep, blkpos, drop=None, prev=None):
    """build_J with slot 10 = the context of the cross attention; prev (Q, 6): previous segment's days (default S['days'])."""
    x, mask, cond = build_J(S, b, j, n_of_b, tau, k, calm, keep, blkpos, drop)
    d = S['days'][b, (j - 1).clamp(min=0)] if prev is None else prev
    x[:, 10] = 0.
    x[:, 10, :6] = ctx_input(d.float())
    x[:, 10, 6] = (j >= 1).float()
    mask[:, 10] = True
    return x, mask, cond


class CtxTop(SiteTop):
    def __init__(self, kind, nsite, d=64, heads=4, nblk=2, p=0.2):
        super().__init__(kind, nsite, d=d, heads=heads, nblk=nblk, p=p)
        assert kind == 'J'
        self.nh = heads
        self.day = nn.Parameter(torch.randn(6, d) * .02)
        self.qp = nn.Linear(d, d)
        self.kv = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, 2 * d))
        self.back = nn.Linear(6 * d, d)
        self.bias = nn.Parameter(torch.zeros(heads, 11))                # D = 1 .. 11
        self.gate = nn.Parameter(torch.zeros(()))
        q, c = torch.arange(6)[:, None], torch.arange(6)[None]
        self.register_buffer('lagi', q + 6 - c - 1, persistent=False)   # lag - 1 of current day q, context day c

    def cross(self, h0, c, ctx, ok):
        B, d, H = len(ctx), h0.shape[-1], self.nh
        q = self.qp(h0[:, None] + c[:, None] + self.day[None]).view(B, 6, H, d // H).transpose(1, 2)
        k, v = self.kv(ctx[..., None]).chunk(2, -1)
        k, v = (z.view(B, 6, H, d // H).transpose(1, 2) for z in (k, v))
        a = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(d // H) + self.bias[:, self.lagi][None], -1)
        self.last = a.detach()
        o = (a @ v).transpose(1, 2).reshape(B, 6 * d)
        return torch.tanh(self.gate) * self.back(o) * ok[:, None]

    def trunk(self, x, mask, cond, typ, site=None):
        if site is None:
            site = torch.full((len(x),), self.default_site, device=x.device, dtype=torch.long)
        ctx, ok = x[:, 10, :6], x[:, 10, 6]
        h = self.inp(x) + self.role(self.rl)[None]
        c = F.silu(self.cin(cond) + self.e_type(typ) + self.e_site(site))
        h = torch.cat([h[:, :1] + self.cross(h[:, 0], c, ctx, ok)[:, None], h[:, 1:]], 1)
        for blk in self.blocks:
            h = blk(h, c, mask)
        return self.ln(h[:, 0])


def load_ctx(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    c = dict(ck['cfg'])
    net = CtxTop(c.pop('kind'), c.pop('nsite'), **c).to(dev)
    net.load_state_dict(ck['net'])
    return net.eval()


class PoolJc(T.PoolJ):
    net = gdays = None
    calls = 0
    site = None

    def pos(self, b, j, gen):
        Q = len(b)
        L = torch.where(torch.rand(Q, device=T.dev, generator=gen) < 1 / 12, 6, 5)
        o = (torch.rand(Q, device=T.dev, generator=gen) * L).long()
        a = torch.minimum((j - o).clamp(min=0), self.n6[b] - L)
        Cb = (self.cc[b, a + L] - self.cc[b, a]) / (4 * (self.hh[b, a + L] - self.hh[b, a])).clamp_min(1)
        return Cb.float(), torch.stack([(j - a).float() / 5, (L == 6).float()], -1)

    def batch(self, t, r, keep, gen, drop=None, own=None):
        b, j = self.b[r], self.j[r]
        Cb, pos = self.pos(b, j, gen)
        jp = (j - 1).clamp(min=0)
        prev = self.S['days'][b, jp]
        if own is not None:
            prev = torch.where(own[:, None], self.gdays[b, jp], prev)
        x, mask, cond = build_Jc(self.S, b, j, self.n6[b], self.tau[b, j], JT.index(t), Cb, keep, pos, drop, prev)
        return x, mask, cond, self.c[t][r], self.f[t][r], self.sid[b]

    @torch.no_grad()
    def refresh(self, gen):
        """every segment drawn once by the current network, given the real previous segment."""
        import b1.b15_gen as GEN
        mid, was = GEN.bins_mid()['J'], self.net.training
        self.net.eval()
        g = torch.zeros_like(self.S['days'])
        for a in range(0, self.N, 8192):
            r = torch.arange(a, min(a + 8192, self.N), device=T.dev)
            b, j = self.b[r], self.j[r]
            Cb, pos = self.pos(b, j, gen)
            keep = (torch.rand(len(r), device=T.dev, generator=gen) < .5).float()
            sid = self.sid[b] if self.site is None else torch.full_like(b, self.site)
            tau = torch.zeros(len(r), 4, dtype=torch.float64, device=T.dev)
            for k, t in enumerate(JT):
                x, mk, cd = build_Jc(self.S, b, j, self.n6[b], tau, k, Cb, keep, pos)
                hq = self.net.trunk(x, mk, cd, torch.full_like(b, k), sid)
                c, fi = GEN.draw(self.net, hq, gen, t == 'S5')
                if fi is None:
                    sg = 2. * c - 1
                else:
                    tau[:, k] = mid[t][c, fi]
            g[b, j] = solve_log(shape_decode(tau, sg, self.S['g'][b, j]), self.S['m6'][b, j], self.S['s6'][b, j])[0].float()
        self.gdays = g
        self.net.train(was)

    def sample(self, t, m, gen):
        if self.calls % (REFRESH * T.NCAT) == 0 and (self.calls or self.warm):
            self.refresh(gen)
        self.calls += 1
        r = torch.randint(0, self.N, (m,), device=T.dev, generator=gen)
        keep = (torch.rand(m, device=T.dev, generator=gen) < .5).float()
        own = torch.rand(m, device=T.dev, generator=gen) < PGEN if self.gdays is not None else None
        return self.batch(t, r, keep, gen, (torch.rand(m, device=T.dev, generator=gen) < .1).float(), own)


_fit = T.fit


def fit(net, kind, Ptr, Pho, lr, seed, cfg, path, tag, site=None):
    """own-segment examples from step 500 on (networks from scratch) or from the start (fine-tuning)."""
    Ptr.net, Ptr.site, Ptr.calls, Ptr.gdays = net, site, 0, None
    Ptr.warm = '/ft' in tag or os.path.exists(f'{path}_state.pt')
    return _fit(net, kind, Ptr, Pho, lr, seed, cfg, path, tag, site)


def train(base, seed):
    T.SiteTop, T.load_net, T.PoolJ, T.MDIR, T.fit = CtxTop, load_ctx, PoolJc, MDIR, fit
    T.top('J', base, seed)


@torch.no_grad()
def report():
    import b1.b15_train as B
    bins = B.load_bins()
    R = {}
    for base in 'AK':
        f = f'{MDIR}/J_{base}_s0'
        if not os.path.exists(f'{f}.json'):
            continue
        new, old = json.load(open(f'{f}.json')), json.load(open(f'{C.ODIR}/m/J_{base}_s0.json'))
        net = load_ctx(f'{f}.pt', B.dev)
        P = PoolJc([B.KASSO], 'ho', bins)
        W = torch.zeros(4, 11, device=B.dev)
        n = 0
        for t in JT:
            for _, (x, mk, cd, c, fi, sid) in P.eval_batches(t, 1):
                net.trunk(x, mk, cd, torch.full_like(c, JT.index(t)))
                a = net.last[x[:, 10, 6] > 0]                             # (Q, H, 6, 6)
                for L in range(11):
                    W[:, L] += a[..., net.lagi == L].sum((0, 2))
                n += len(a)
        cnt = torch.stack([(net.lagi == L).sum() for L in range(11)]).float()
        R[base] = dict(hold_ctx=new['hold'], hold_topj=old['hold'], zs=new.get('zs_hold'), step=new['step'], sec=new['sec'], gate=float(torch.tanh(net.gate)),
                       bias=net.bias.mean(0).tolist(), bias_heads=net.bias.tolist(), attention_per_pair=(W.mean(0) / n / cnt).tolist())
        print(base, json.dumps({k: v for k, v in R[base].items() if k != 'bias_heads'}), flush=True)
    json.dump(R, open(f'{RD}/ctx.json', 'w'), indent=1)


if __name__ == '__main__':
    train(sys.argv[2], int(sys.argv[3])) if sys.argv[1] == 'train' else report()
