"""B15 shared pieces: month blocks, exact log coordinates, TopM (month -> 6 d) and TopJ (6 d -> 1 d) tokens and networks.

Month block = BSEG (12 blocks of 5 six-day segments, the last one 6), the definition already used by T2 / M_b.
Block quantities (population definitions, all from the 6-d quantities, hence exact):
  wind   mu_b = mean m6_j,  sig_b^2 = mean s6_j^2 + mean (m6_j - mu_b)^2  (= variance of the block's daily means)
  solar  weights w_j = Ecs_j / sum Ecs;  K_b = sum w_j k6_j (= E_b / Ecs_b),  sigK_b^2 = sum w_j (sK6_j^2 + (k6_j - K_b)^2)
  calm   C_b = SU * calendar calm hours of the block (unit of S_year), input as the fraction of the block's calendar hours
Log coordinates (both levels): x_j = exp(a + b w_j), w = standardised (zero mean, unit std) log x; given w, (a, b) are solved so
  that the weighted mean and std are the given ones (cv is increasing in b: bisection). w -> DCT-II budget tokens tau_k, sign.
TopM tokens of a block with n segments: RHO = between / (between + within), T1..T(n-2), S of w(m6), V1..V(n-1) = stick-breaking
  shares of w_j s6_j^2 in the within budget; the same for solar with prefix K.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from b1.b2core import Bins2
from b1.b3core import Net3
from b1.b4core import BSEG, NBLK, SU
from b1.core import CALM, NB
from b1.prep import OUT

ODIR = f'{OUT}/b15'
N6 = 61
BLEN = np.diff(BSEG)
BIS = 100
BMAX = 200.


# ------------------------------------------------------------------ log coordinates
def solve_log(w, mean, std, wt=None):
    """torch float64: w (..., n) zero mean / unit std shape, mean, std (...), wt (..., n) weights summing to 1 (None: equal)
    -> x (..., n) = exp(a + b w) with the exact weighted mean and std, and fail (...) bool (cv not reachable)."""
    w, mean, std = w.double(), mean.double(), std.double()
    n = w.shape[-1]
    lw = torch.full_like(w, -math.log(n)) if wt is None else torch.log(wt.double().clamp_min(1e-300))
    p = lw.exp()
    cv = torch.where(mean > 0, std / mean.clamp_min(1e-300), torch.zeros_like(mean))

    def rel(b):
        e = b[..., None] * w
        return torch.exp(e - torch.logsumexp(e + lw, -1, keepdim=True))        # x / mean

    def cv_of(b):
        r = rel(b)
        return ((p * (r - 1) ** 2).sum(-1)).sqrt()
    lo, hi = torch.zeros_like(cv), torch.full_like(cv, BMAX)
    fail = cv_of(hi) < cv
    for _ in range(BIS):
        mid = (lo + hi) / 2
        up = cv_of(mid) < cv
        lo, hi = torch.where(up, mid, lo), torch.where(up, hi, mid)
    b = (lo + hi) / 2
    return mean[..., None] * rel(b), fail, b


def log_shape(x):
    """numpy (..., n) > 0 -> w (zero mean, unit std of log x), b = std(log x)."""
    lx = np.log(np.maximum(x, 1e-12))
    s = lx.std(-1)
    return (lx - lx.mean(-1, keepdims=True)) / np.where(s > 1e-9, s, 1)[..., None], s


# ------------------------------------------------------------------ DCT budget of a standardised shape (sum w^2 = n)
def dct(n):
    i = np.arange(n)
    P = np.stack([np.sqrt(2 / n) * np.cos(np.pi * (i + .5) * k / n) for k in range(1, n)])
    P[0] *= -1                                                                   # phi_1 rising
    return P


DCT = {n: dct(n) for n in (5, 6)}


def shape_tokens(w, g):
    """numpy w (N, n), g (N,) orientation -> tau (N, n-2), sign (N,)."""
    n = w.shape[1]
    c = w @ DCT[n].T
    rem = (w ** 2).sum(1)
    tau = np.zeros((len(w), n - 2))
    for k in range(n - 2):
        ok = rem > 1e-8
        t = np.where(ok, c[:, k] / np.sqrt(np.where(ok, rem, 1)), 0.)
        tau[:, k] = np.clip(t * (g if k == 0 else 1), -1, 1)
        rem = np.clip(rem - c[:, k] ** 2, 0, None)
    return tau, np.where(c[:, n - 2] < 0, -1., 1.)


def shape_decode(tau, sig, g):
    """torch tau (..., n-2), sig, g (...) -> w (..., n), zero mean, sum w^2 = n."""
    n = tau.shape[-1] + 2
    tau = tau.double()
    rem = torch.full_like(tau[..., 0], float(n))
    cs = []
    for k in range(n - 2):
        ck = tau[..., k] * (g.double() if k == 0 else 1) * rem.sqrt()
        cs.append(ck)
        rem = (rem - ck ** 2).clamp_min(0)
    cs.append(sig.double() * rem.sqrt())
    return torch.stack(cs, -1) @ torch.tensor(DCT[n], dtype=torch.float64, device=tau.device)


def sgn(d):
    return np.where(d < 0, -1., 1.)


# ------------------------------------------------------------------ slim sequences
def slim(q, calendar=False):
    """the arrays TopM / TopJ need from a sequence (real values)."""
    n6 = q['H'] // 144
    h = q['h']
    v = q['v'] if 'v' in q else h[1]['V']
    nd = q.get('ndays', q['H'] // 24)
    cal = np.arange(q['H']) < nd * 24
    E, Ec = h[144]['E'].astype(float), h[144]['Ecs'].astype(float)
    return dict(m6=h[144]['V'].astype(float), s6=q['given'][:, 0].astype(float), k6=np.where(Ec > 0, E / np.where(Ec > 0, Ec, 1), 0.),
                sk6=q['given'][:, 1].astype(float), ecs=Ec, days=h[24]['V'].reshape(n6, 6).astype(float),
                calm=SU * ((v < CALM) & cal).reshape(n6, 144).sum(1).astype(float), hrs=cal.reshape(n6, 144).sum(1).astype(float),
                doy=q['doya'][72::144][:n6].astype(float), t0=str(q['t0']))


def block_q(s, a, n):
    """numpy block quantities for starts a (N,), n segments. s = slim dict. -> dict of (N,) and the (N, n) pieces."""
    i = a[:, None] + np.arange(n)
    m, sd, k, sk, ec = (s[x][i] for x in ('m6', 's6', 'k6', 'sk6', 'ecs'))
    mu = m.mean(1)
    sb2 = ((m - mu[:, None]) ** 2).mean(1)
    si2 = (sd ** 2).mean(1)
    T = ec.sum(1)
    okK = (ec > 0).all(1) & (k > 0).all(1)
    w = np.where(T[:, None] > 0, ec / np.where(T > 0, T, 1)[:, None], 1 / n)
    Kb = (w * k).sum(1)
    kb2, ki2 = (w * (k - Kb[:, None]) ** 2).sum(1), (w * sk ** 2).sum(1)
    return dict(mu=mu, sig=np.sqrt(sb2 + si2), K=Kb, sigK=np.sqrt(kb2 + ki2), C=s['calm'][i].sum(1) / (SU * np.maximum(s['hrs'][i].sum(1), 1)),
                Cabs=s['calm'][i].sum(1), doy=s['doy'][np.minimum(a + n // 2, len(s['doy']) - 1)], okK=okK, m=m, sd=sd, k=k, sk=sk, w=w,
                sb2=sb2, si2=si2, kb2=kb2, ki2=ki2)


# ------------------------------------------------------------------ TopM tokens
MW = ['RHO', 'T1', 'T2', 'T3', 'T4', 'S', 'V1', 'V2', 'V3', 'V4', 'V5']
MTYPES = MW + ['K' + t for t in MW]
MI = {t: i for i, t in enumerate(MTYPES)}


def mtypes(n):
    """token order of a block with n segments."""
    w = ['RHO'] + [f'T{k}' for k in range(1, n - 1)] + ['S'] + [f'V{k}' for k in range(1, n)]
    return w + ['K' + t for t in w]


def sticks(v):
    """(N, n) >= 0 -> (N, n-1) stick-breaking shares."""
    r = np.cumsum(v[:, ::-1], 1)[:, ::-1]
    return np.where(r[:, :-1] > 1e-15, v[:, :-1] / np.where(r[:, :-1] > 1e-15, r[:, :-1], 1), 0.)


def mtok(B, g, gK):
    """block_q dict -> x (N, 22), ok (N, 22)."""
    N, n = B['m'].shape
    X, ok = np.zeros((N, len(MTYPES))), np.zeros((N, len(MTYPES)), bool)
    for pre, y, b2, i2, s2, gg, good in (('', B['m'], B['sb2'], B['si2'], B['sd'] ** 2 / n, g, np.ones(N, bool)),
                                         ('K', B['k'], B['kb2'], B['ki2'], B['w'] * B['sk'] ** 2, gK, B['okK'])):
        tot = b2 + i2
        X[:, MI[pre + 'RHO']] = np.where(tot > 0, b2 / np.where(tot > 0, tot, 1), 0.)
        w, s = log_shape(np.where(good[:, None], y, 1.))
        tau, sg = shape_tokens(w, gg)
        for k in range(n - 2):
            X[:, MI[f'{pre}T{k + 1}']] = tau[:, k]
        X[:, MI[pre + 'S']] = sg > 0
        V = sticks(s2)
        for k in range(n - 1):
            X[:, MI[f'{pre}V{k + 1}']] = V[:, k]
        for t in mtypes(n):
            if t.startswith('K') == (pre == 'K'):
                ok[:, MI[t]] = good & (tot > 0)
    return X, ok


def mdecode(X, n, mu, sig, K, sigK, w, g, gK, upto=None):
    """torch (float64): token values X (B, 22) -> m6, s6, k6, sk6 (B, n) and fail counts. Exact by construction."""
    out, fail = [], 0
    for pre, mean, sd, wt, gg in (('', mu, sig, None, g), ('K', K, sigK, w, gK)):
        tot = sd.double() ** 2
        rho = X[:, MI[pre + 'RHO']].double()
        tau = torch.stack([X[:, MI[f'{pre}T{k + 1}']] for k in range(n - 2)], -1)
        sh = shape_decode(tau, X[:, MI[pre + 'S']] * 2 - 1, gg)
        x, f, _ = solve_log(sh, mean, (rho * tot).clamp_min(0).sqrt(), wt)
        fail += f
        rem = (1 - rho) * tot
        vs = []
        for k in range(n - 1):
            v = X[:, MI[f'{pre}V{k + 1}']].double() * rem
            vs.append(v)
            rem = (rem - v).clamp_min(0)
        vs.append(rem)
        ww = torch.full_like(x, 1 / n) if wt is None else wt.double()
        out += [x, (torch.stack(vs, -1) / ww.clamp_min(1e-300)).clamp_min(0).sqrt()]
    return out[0], out[1], out[2], out[3], fail


def mpartial(vals, known, n):
    """the segment values already determined by the known tokens: (B, 6, 8) = value and flag of m6, s6, k6, sk6.
    vals = (m6, s6, k6, sk6) (B, n) (training: real; generation: mdecode of the tokens drawn so far). RHO and the taus come
    before S, so m6 is determined once S is known; s6_j once V_1..V_j are known."""
    m, s, k, sk = vals
    Z = torch.zeros(m.shape[0], 6, 8, device=m.device)
    for c, (pre, x, y) in enumerate((('', (m - 5) / 3, s / 3), ('K', k, 5 * sk))):
        fs = known[:, MI[pre + 'S']].float()[:, None]
        Z[:, :n, 4 * c] = x[:, :n].float() * fs
        Z[:, :n, 4 * c + 1] = fs
        for j in range(n):
            fv = known[:, MI[f'{pre}V{min(j + 1, n - 1)}']].float()
            Z[:, j, 4 * c + 2] = y[:, j].float() * fv
            Z[:, j, 4 * c + 3] = fv
    return Z


# ------------------------------------------------------------------ TopM input tokens
FM, RM = 64, 4                                  # feature width; roles 0 query, 1 block, 2 previous segments, 3 current segments


def build_M(bq, i, n, X, known, part, prev, prev_ok, g, gK, keep, typ_id):
    """bq (B, 12, 7): mu, sig, C, K, sigK, sin doy, cos doy; i (B,) block index; prev (B, 2, 4) m6, s6, k6, sk6 of the last two
    segments of the previous block; part = mpartial. keep (B,) 1 = calm given. -> x, mask, cond."""
    B, dev = X.shape[0], X.device
    ar = torch.arange(B, device=dev)
    kf = known.float()
    cur = bq[ar, i]
    q = torch.zeros(B, FM, device=dev)
    q[:, 0:22], q[:, 22:44] = X.float() * kf, kf
    q[:, 44], q[:, 45], q[:, 46] = float(n == 6), g.float(), gK.float()
    q[:, 47], q[:, 48] = (cur[:, 0] - 5) / 3, cur[:, 1] / 3
    q[:, 49], q[:, 50], q[:, 51], q[:, 52] = cur[:, 2] * keep, keep, cur[:, 3], 5 * cur[:, 4]
    blk = torch.zeros(B, NBLK, FM, device=dev)
    blk[..., 0], blk[..., 1] = (bq[..., 0] - 5) / 3, bq[..., 1] / 3
    blk[..., 2], blk[..., 3] = bq[..., 2] * keep[:, None], keep[:, None].expand(-1, NBLK)
    blk[..., 4], blk[..., 5], blk[..., 6], blk[..., 7] = bq[..., 3], 5 * bq[..., 4], bq[..., 5], bq[..., 6]
    rel = torch.arange(NBLK, device=dev)[None] - i[:, None]
    blk[..., 8], blk[..., 9], blk[..., 10] = rel / 6, (rel == 0).float(), (rel.abs() == 1).float() * rel
    pv = torch.zeros(B, 2, FM, device=dev)
    pv[..., 0], pv[..., 1], pv[..., 2], pv[..., 3] = (prev[..., 0] - 5) / 3, prev[..., 1] / 3, prev[..., 2], 5 * prev[..., 3]
    pv[:, 1, 4] = 1.
    sg = torch.zeros(B, 6, FM, device=dev)
    sg[..., :8] = part
    sg[..., 8:14] = torch.eye(6, device=dev)[None]
    x = torch.cat([q[:, None], blk, pv, sg], 1)
    mask = torch.zeros(B, x.shape[1], dtype=torch.bool, device=dev)
    mask[:, 13:15] = ~prev_ok[:, None]
    mask[:, 15 + n:] = True
    s, c = cur[:, 5], cur[:, 6]
    return x, mask, torch.stack([s, c, 2 * s * c, c * c - s * s], -1)


ROLE_M = [0] + [1] * 12 + [2] * 2 + [3] * 6


class SiteTop(Net3):
    """Net3 of the TopNet size with a site token in the conditioning (as B12's SiteNet)."""

    def __init__(self, kind, nsite, d=64, heads=4, nblk=2, p=0.2):
        feat, nr, nt = (FM, RM, len(MTYPES)) if kind == 'M' else (FJ, RJ, len(JT))
        super().__init__(feat, nr, nt, 4, d=d, heads=heads, nblk=nblk, p=p)
        self.e_site = nn.Embedding(nsite, d)
        self.kind, self.default_site = kind, nsite - 1
        self.cfg = dict(kind=kind, nsite=nsite, d=d, heads=heads, nblk=nblk, p=p)
        self.register_buffer('rl', torch.tensor(ROLE_M if kind == 'M' else ROLE_J), persistent=False)

    def trunk(self, x, mask, cond, typ, site=None):
        if site is None:
            site = torch.full((len(x),), self.default_site, device=x.device, dtype=torch.long)
        h = self.inp(x) + self.role(self.rl)[None]
        c = F.silu(self.cin(cond) + self.e_type(typ) + self.e_site(site))
        for blk in self.blocks:
            h = blk(h, c, mask)
        return self.ln(h[:, 0])

    def forward(self, x, mask, cond, typ, cbin, site=None):
        hq = self.trunk(x, mask, cond, typ, site)
        return self.head_c(hq), self.fine(hq, cbin.clamp_min(0))


def save_net(net, path, **extra):
    torch.save(dict(net=net.state_dict(), cfg=net.cfg, **extra), path)


def load_net(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    c = dict(ck['cfg'])
    net = SiteTop(c.pop('kind'), c.pop('nsite'), **c).to(dev)
    net.load_state_dict(ck['net'])
    return net.eval()


def add_kasso(net):
    old = net.e_site.weight.data
    e = nn.Embedding(old.shape[0] + 1, old.shape[1]).to(old.device)
    e.weight.data[:-1], e.weight.data[-1] = old, old.mean(0)
    net.e_site, net.default_site = e, old.shape[0]
    net.cfg = dict(net.cfg, nsite=old.shape[0] + 1)
    return net


# ------------------------------------------------------------------ TopJ input tokens (build_top without the 24-d knob)
JT = ['T1', 'T2', 'T3', 'T4', 'S5']
FJ, RJ = 24, 12                                  # roles: 0 query, 1..9 segments j-4..j+4, 10 previous segment's days, 11 calm
ROLE_J = list(range(12))


def build_J(S, b, j, n_of_b, tau, k, calm, keep, blkpos, drop=None):
    """S: dict of (R, N) tensors m6, s6, zs6, k6, zsk6, g, doy and days (R, N, 6); b, j (Q,); n_of_b (Q,) number of segments;
    tau (Q, 4) with the first k known; calm (Q,) fraction of the segment's month block, keep (Q,), blkpos (Q, 2)."""
    Q, dev = len(b), S['m6'].device
    N = S['m6'].shape[1]
    dg = drop if drop is not None else torch.zeros(Q, device=dev)
    off = torch.arange(-4, 5, device=dev)
    jj = j[:, None] + off
    ok = (jj >= 0) & (jj < n_of_b[:, None])
    jc = jj.clamp(0, N - 1)
    B_ = b[:, None]
    x = torch.zeros(Q, RJ, FJ, device=dev)
    sg = x[:, 1:10]
    sg[..., 0], sg[..., 1] = (S['m6'][B_, jc] - 5) / 3, S['zs6'][B_, jc] * (1 - dg[:, None])
    sg[..., 2], sg[..., 3] = S['k6'][B_, jc], S['zsk6'][B_, jc] * (1 - dg[:, None])
    sg[..., 4], sg[..., 5], sg[..., 7] = off / 4, (off == 0).float(), S['g'][B_, jc]
    jp = (j - 1).clamp(min=0)
    dp, mp, sp = S['days'][b, jp], S['m6'][b, jp][:, None], S['s6'][b, jp][:, None].clamp_min(.1)
    x[:, 10, :6], x[:, 10, 6:12] = (dp - 5) / 3, (dp - mp) / sp
    x[:, 11, 0], x[:, 11, 1], x[:, 11, 2:4] = calm * keep, keep, blkpos
    known = (torch.arange(4, device=dev)[None] < k).float()
    x[:, 0, 0:4] = tau.float() * known
    x[:, 0, 4], x[:, 0, 5], x[:, 0, 6] = S['g'][b, j], (S['m6'][b, j] - 5) / 3, S['s6'][b, j] / 3
    x[:, 0, 7], x[:, 0, 8], x[:, 0, 9] = calm * keep, keep, dg
    x[:, 0, 10] = S['s6'][b, j] / S['m6'][b, j].clamp_min(.1)
    mask = torch.zeros(Q, RJ, dtype=torch.bool, device=dev)
    mask[:, 1:10], mask[:, 10] = ~ok, j < 1
    dy = S['doy'][b, j]
    return x, mask, torch.stack([torch.sin(dy), torch.cos(dy), torch.sin(2 * dy), torch.cos(2 * dy)], -1)


def g6(m6):
    """orientation sign of every segment (TopNet's g): sign(m6_next - m6_prev)."""
    from b1.b3core import g_sign
    return g_sign(m6)


def fit_bins(x):
    return Bins2(x)


def midpoints(b, dev):
    return torch.tensor((b.fe[:, :-1] + b.fe[:, 1:]) / 2, dtype=torch.float64, device=dev)
