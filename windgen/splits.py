"""From the daily mean to 3 h: W3 / W4 / W5 (1 d -> 12 h -> 6 h -> 3 h wind), K1 .. K5 (solar energy shares)
and the amplitude A_r of the hourly residual (one number per 6 h). One object holds a batch of synthetic years.

Continuity comes from here: every split reads its parent, the parents on both sides (also the one after it, which is why every level is
generated some days ahead of the next finer one), the four children already drawn on the left and the coarser levels around it; the
boundary weight then scales the probability of every candidate token by how its steps to the left child and to the next parent look.

The W nets know the day's number of low 3-h blocks n_L, not where they are. On a
day with n_L = 8 and a mean < 4.47 a candidate with a child mean >= 4.47 cannot be drawn.
"""
import json

import numpy as np
import torch

from windgen.hourly import line_variation
from windgen.inputs import GROUPS, TYPE_ID, State, boundary_logw, load_rhythm, split_inputs, split_net, wind_inputs
from windgen.segments import CALM, SPLITS, WEIGHTS, children
from windgen.tokens import Bins, draw

dev = 'cuda'


class Splits:
    def __init__(self, seqs, D):
        """seqs: one dict per row without any real value below 6 days (blocks.template)."""
        self.B, self.M = len(seqs), load_rhythm(dev)
        self.con = json.load(open(f'{WEIGHTS}/constants.json'))
        ts = self.ts = State(seqs, D['norm'], dev, real=False)
        for c, nm in ((0, 'V'), (1, 'E')):
            ts.hk[144][..., c] = torch.tensor(np.stack([q['h'][144][nm] for q in seqs]), dtype=torch.float32, device=dev)
        ts.m6 = ts.hk[144][..., 0].clone()
        self.H = int(ts.nh.max())
        self.in_year = torch.arange(self.H // 3, device=dev)[None] < torch.tensor([q['ndays'] * 8 for q in seqs], device=dev)[:, None]
        load = lambda f: torch.load(f'{WEIGHTS}/{f}', map_location=dev, weights_only=False)
        W, A = load('wind.pt'), load('amplitude.pt')
        self.nets = {t: split_net(W[t], True).eval() for t in ('W3', 'W4', 'W5')}
        self.nets['K'], self.nets['A6'] = split_net(load('solar.pt'), False).eval(), split_net(A['net'], True).eval()
        self.mid = {t: Bins(*b).middle(dev) for t, b in D['bins'].items()}
        self.mid['A6'], self.amp_norm, self.line_norm = Bins(*A['bins']).middle(dev), A['amp_norm'], A['line_norm']
        self.bw = load('boundary.pt')
        self.group = {t: g for g, v in GROUPS.items() for t in v}
        self.gen = None

    def query(self, typ, toks, extra=None):
        net = self.nets[self.group[typ]]
        return net, net.trunk(*toks, torch.full((self.B,), TYPE_ID[typ], device=dev), extra)

    def draw(self, typ, i, extra=None):
        """one solar or amplitude token for every row -> value. These networks are told that the 24-day statistics are missing."""
        drop = torch.zeros(self.B, 3, device=dev)
        drop[:, 0] = 1.
        ii = torch.full((self.B,), i, device=dev)
        net, hq = self.query(typ, split_inputs(self.ts, typ, self.bb, ii, self.M, self.con, self.amp_norm, drop), extra)
        c, f = draw(net, hq, self.gen)
        return self.mid[typ][c, f]

    def amplitude(self, i):
        """A_r of 6-h block i, given the variation of the smooth line (3-h means known so far, 4 blocks ahead at most)."""
        k = min(2 * i + 10, self.ts.hk[3].shape[1])
        self.ts.A6[:, i] = self.draw('A6', i, line_variation(self.ts.hk[3][:, :k, 0], i, self.line_norm))

    def derive_upper(self, j):
        """3-d and 2-d means from the daily means of segment j."""
        hk = self.ts.hk
        d = hk[24][:, 6 * j:6 * j + 6, 0]
        for h in (0, 1):
            dd = d[:, 3 * h:3 * h + 3]
            hk[72][:, 2 * j + h, 0] = dd.mean(1)
            hk[48][:, 2 * j + h, 0] = dd[:, 1:].mean(1)
            f1 = torch.where(hk[144][:, j, 0] > 0, .5 * hk[72][:, 2 * j + h, 0] / hk[144][:, j, 0].clamp_min(1e-6), torch.full_like(dd[:, 0], .5))
            hk[72][:, 2 * j + h, 3] = (f1 - .5).abs()
            V72 = hk[72][:, 2 * j + h, 0]
            fa = torch.where(V72 > 0, dd[:, 0] / 3 / V72.clamp_min(1e-6), torch.full_like(V72, 1 / 3))
            hk[24][:, 6 * j + 3 * h, 3] = (fa - 1 / 3).abs()
            hk[48][:, 2 * j + h, 3] = (fa - 1 / 3).abs()
            V48 = hk[48][:, 2 * j + h, 0]
            fb = torch.where(V48 > 0, .5 * dd[:, 1] / V48.clamp_min(1e-6), torch.full_like(V48, .5))
            hk[24][:, 6 * j + 3 * h + 1, 3] = hk[24][:, 6 * j + 3 * h + 2, 3] = (fb - .5).abs()

    # ------------------------------------------------------------ splits
    def solar(self, typ, i):
        ts = self.ts
        s = typ[1:]
        kp = SPLITS[s][0]
        (ka, ia), (kb, ib) = children(s, i)
        P = ts.hk[kp][:, i]
        f = self.draw(typ, i)
        A, Bc = ts.hk[ka][:, ia], ts.hk[kb][:, ib]
        r = torch.where(P[:, 2] > 0, A[:, 2] / P[:, 2].clamp_min(1e-6), torch.zeros_like(f))
        ok = (A[:, 2] > 0) & (Bc[:, 2] > 0) & (P[:, 1] > 0)
        f = torch.where(ok, f, r)
        ts.hk[ka][:, ia, 1] = f * P[:, 1]
        ts.hk[kb][:, ib, 1] = (1 - f) * P[:, 1]
        ts.hk[ka][:, ia, 4] = ts.hk[kb][:, ib, 4] = torch.where(ok, (f - r).abs(), torch.zeros_like(f))

    def weight(self, s, a, b, left, right, ka):
        """log weight of the candidate children (a, b): steps left child -> a, a -> b, b -> next parent, in units of the typical step.
        The weights were fitted once so that unconstrained samples have the step statistics of the training years."""
        if left is None or right is None:
            return 0.
        sc = self.con['step'][str(ka)]
        ex = lambda z: z.view(-1, *([1] * (a.dim() - 1))).double()
        e = torch.stack([(a.double() - ex(left)) / sc, (b.double() - a.double()) / sc, (ex(right) - b.double()) / sc], -1)
        return boundary_logw(self.bw[s], e)

    def excluded(self, kp, i, ka, ia, a, b):
        """(B, C) True where a candidate breaks an all-low day."""
        ts = self.ts
        day = torch.full((self.B,), i * kp // 24, device=dev)
        low = (ts.low_count(24, self.bb, day)[0] == 8) & (ts.hk[24][self.bb, day.clamp(max=ts.hk[24].shape[1] - 1), 0] < CALM)
        low = low & self.in_year[:, min(ia * (ka // 3), self.in_year.shape[1] - 1)]
        return low[:, None] & ((a >= CALM) | (b >= CALM))

    def pick(self, logp, bad):
        """one draw per row among the allowed candidates (none allowed: the first one)."""
        none = bad.all(1)
        tot = logp.masked_fill(bad, float('-inf'))
        tot = torch.where(none[:, None], torch.zeros_like(tot), tot)
        idx = torch.multinomial(torch.softmax(tot, -1), 1, generator=self.gen).squeeze(1)
        return torch.where(none, torch.zeros_like(idx), idx)

    def wind(self, s, i):
        """split s of parent i: coarse bin, then fine bin (W5: both at once), weighted by the boundary weight."""
        ts, typ, kp = self.ts, f'W{s}', SPLITS[s][0]
        (ka, ia), (kb, ib) = children(s, i)
        ii = torch.full((self.B,), i, device=dev)
        mu, ls, p, _, _ = self.M(ts, kp, self.bb, ii, self.con)
        mu, sg, pd = mu.double(), ls.double().exp(), p.double()
        *toks, nl = wind_inputs(ts, typ, self.bb, ii, self.M, self.con, self.amp_norm)
        net, hq = self.query(typ, toks, nl)
        lpc = torch.log_softmax(net.head_c(hq), -1).double()

        def kids(z):
            e = (lambda u: u[:, None]) if z.dim() > 1 else (lambda u: u)
            f = torch.sigmoid(e(mu) + e(sg) * z.double())
            f = torch.where(e(pd) > 0, f, torch.full_like(f, .5))
            return 2 * e(pd) * f, 2 * e(pd) * (1 - f), f
        left = ts.hk[ka][:, ia - 1, 0] if ia > 0 else None
        right = ts.hk[kp][:, i + 1, 0] if i + 1 < self.H // kp else None
        mid = self.mid[typ]
        nc, nf = mid.shape
        a, b, _ = kids(mid.reshape(-1)[None].expand(self.B, -1))                    # children of every token
        bad = self.excluded(kp, i, ka, ia, a.float(), b.float())
        if s == '5':
            lp = (lpc[:, :, None] + torch.log_softmax(net.head_f(hq[:, None] + net.e_c.weight[None]), -1).double()).reshape(self.B, -1)
            k = self.pick(lp + self.weight(s, a, b, left, right, ka), bad)
            c, f = torch.div(k, nf, rounding_mode='floor'), k % nf
        else:
            bad = bad.view(self.B, nc, nf)
            a, b, _ = kids(mid[:, nf // 2][None].expand(self.B, -1))
            c = self.pick(lpc + self.weight(s, a, b, left, right, ka), bad.all(-1))
            lf = torch.log_softmax(net.fine(hq, c), -1).double()
            bf = bad[self.bb, c]
            lf = torch.where(bf.all(1, keepdim=True), lf, lf.masked_fill(bf, float('-inf')))
            f = torch.multinomial(torch.softmax(lf, -1), 1, generator=self.gen).squeeze(1)
            f = torch.where(bf.all(1), torch.zeros_like(f), f)
        a, b, f_ = kids(mid[c, f])
        a, b, f_ = a.float(), b.float(), f_.float()
        ts.hk[ka][:, ia, 0] = a
        ts.hk[kb][:, ib, 0] = b
        ts.hk[ka][:, ia, 3] = ts.hk[kb][:, ib, 3] = (f_ - .5).abs()
