"""The wind / solar skeleton below the daily mean: W3 / W4 / W5 (1 d -> 12 h -> 6 h -> 3 h wind), K1 .. K5 (solar energy shares)
and the amplitude A_r of the hourly residual (one number per 6 h). One object holds a batch of synthetic years.

Continuity comes from here: every split reads its parent, the parents on both sides (also the one after it, which is why every level is
generated some days ahead of the next finer one), the four children already drawn on the left and the coarser levels around it; the
boundary weight then scales the probability of every candidate token by how its steps to the left child and to the next parent look.

The W nets know the day's number of low 3-h blocks n_L (query slots 5-8 and one extra input), not where they are. On a
day with n_L = 8 and a mean < 4.47 a candidate with a child mean >= 4.47 cannot be drawn.
"""
import pickle

import numpy as np
import torch

import b1.b13_train as T
import b1.b20_lib as L
import b1.b21_ar as AR
from b1.b3core import LI, SPLIT3, TState3
from b1.b6core import build6, group_of, load_m, m_t, phi_low
from b1.b9_low import set_c3
from b1.core import CALM, SPL, TState, children
from b1.prep import OUT

dev = 'cuda'


class Skeleton:
    def __init__(self, seqs, D, sst, ar_step=1000):
        """seqs: one dict per row without real values below 6 d (blocks.clean_q)."""
        self.B, self.sst, self.M = len(seqs), sst, load_m(dev)
        ts = self.ts = TState3(TState(seqs, D['st'], dev, real=False), seqs, dev, real=False)
        for col, nm in ((0, 'V'), (1, 'E')):
            ts.hk[144][..., col] = torch.tensor(np.stack([q['h'][144][nm] for q in seqs]), dtype=torch.float32, device=dev)
        ts.m6raw = ts.hk[144][..., 0].clone()
        self.H = int(ts.nh.max())
        n3 = self.H // 3
        self.in_year = torch.arange(n3, device=dev)[None] < torch.tensor([q['ndays'] * 8 for q in seqs], device=dev)[:, None]
        set_c3(ts, torch.zeros(self.B, n3, device=dev))
        ck = torch.load(f'{OUT}/b20/m/F.pt', map_location=dev, weights_only=False)
        self.nets = {t: L.cnt_from(ck[t], ck['nsite'], ck['site0']).eval() for t in ck['trained']}
        self.nets['K'] = T.load_net('low', T.tag('K', 'low', 'K', 0) + '_K.pt', T.COLS['K']['size'])[0].eval()
        self.mid = {t: torch.tensor((b.fe[:, :-1] + b.fe[:, 1:]) / 2, dtype=torch.float32, device=dev) for t, b in D['bins6'].items()}
        self.nets['A6'], self.mid['A6'], self.ARN, self.AIN = AR.amp_net(ar_step)
        W = pickle.load(open(f'{OUT}/b6_w_r1.pkl', 'rb'))['tilt']
        self.bw = {s: W[s] for s in (3, 4, 5)}
        self.gen = None

    # ------------------------------------------------------------ nets
    def drop(self):
        """the trained 'no 24-d input' flag (K1 .. K5 and the amplitude)."""
        d = torch.zeros(self.B, 3, device=dev)
        d[:, 0] = 1.
        return d

    def head(self, typ, toks):
        x, role, m, cond = toks
        net = self.nets[group_of(typ)]
        hq = net.trunk(x, role, m, cond, torch.full((self.B,), LI[typ], device=dev))
        return net, hq, net.head_c(hq)

    def draw(self, typ, i):
        """one K or amplitude token for every row -> value."""
        toks = build6(self.ts, typ, self.bb, torch.full((self.B,), i, device=dev), self.M, self.sst, self.drop(), self.ARN)
        net, hq, lc = self.head(typ, toks)
        c = torch.multinomial(torch.softmax(lc, -1), 1, generator=self.gen).squeeze(1)
        f = torch.multinomial(torch.softmax(net.fine(hq, c), -1), 1, generator=self.gen).squeeze(1)
        return self.mid[typ][c, f]

    def amp(self, i):
        """A_r of 6-h block i; A_I = the variation of the smooth line itself, from the 3-h means known so far (4 days ahead at most)."""
        k = min(2 * i + 10, self.ts.hk[3].shape[1])
        ai = AR.ai_feat(self.ts.hk[3][:, :k, 0], i, self.AIN)
        L.CV['v'] = ai
        self.ts.A6[:, i] = self.draw('A6', i)
        L.CV['v'] = None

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
    def k_split(self, typ, i):
        ts = self.ts
        s, _ = SPLIT3[typ]
        kp = SPL[s][1]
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

    def boundary_logw(self, s, a, b, left, right, ka):
        """log weight of the candidate children (a, b): steps left child -> a, a -> b, b -> next parent, in units of the typical step.
        The weights were fitted once so that unconstrained samples have the step statistics of the training years."""
        if left is None or right is None:
            return 0.
        w = self.bw[s]
        sc = self.sst['sig_l'][str(ka)]
        ex = lambda z: z.view(-1, *([1] * (a.dim() - 1))).double()
        e = torch.stack([(a.double() - ex(left)) / sc, (b.double() - a.double()) / sc, (ex(right) - b.double()) / sc], -1)
        return w.logw_t(phi_low(e, w.thr))

    def excluded(self, kp, i, ka, ia, a, b):
        """(B, C) True where a candidate breaks an all-low day."""
        ts = self.ts
        day = torch.full((self.B,), i * kp // 24, device=dev)
        low = (L.cnt_c3(ts, 24, self.bb, day) == 8) & (ts.hk[24][self.bb, day.clamp(max=ts.hk[24].shape[1] - 1), 0] < CALM)
        low = low & self.in_year[:, min(ia * (ka // 3), self.in_year.shape[1] - 1)]
        return low[:, None] & ((a >= CALM) | (b >= CALM))

    def pick(self, logp, bad):
        """one draw per row among the allowed candidates (none allowed: the first one)."""
        none = bad.all(1)
        tot = logp.masked_fill(bad, float('-inf'))
        tot = torch.where(none[:, None], torch.zeros_like(tot), tot)
        idx = torch.multinomial(torch.softmax(tot, -1), 1, generator=self.gen).squeeze(1)
        return torch.where(none, torch.zeros_like(idx), idx)

    def w_split(self, s, i):
        """split s of parent i: coarse bin, then fine bin (W5: both at once), weighted by the boundary weight."""
        ts, typ, kp = self.ts, f'W{s}', SPL[s][1]
        (ka, ia), (kb, ib) = children(s, i)
        ii = torch.full((self.B,), i, device=dev)
        mu, ls, p, _, _ = m_t(self.M, ts, kp, self.bb, ii, self.sst)
        mu, sg, pd = mu.double(), ls.double().exp(), p.double()
        net, hq, lc = self.head(typ, L.build_f(ts, typ, self.bb, ii, self.M, self.sst, None, self.ARN))
        lpc = torch.log_softmax(lc, -1).double()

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
        if s == 5:
            lp = (lpc[:, :, None] + torch.log_softmax(net.head_f(hq[:, None] + net.e_c.weight[None]), -1).double()).reshape(self.B, -1)
            k = self.pick(lp + self.boundary_logw(s, a, b, left, right, ka), bad)
            c, f = torch.div(k, nf, rounding_mode='floor'), k % nf
        else:
            bad = bad.view(self.B, nc, nf)
            a, b, _ = kids(mid[:, nf // 2][None].expand(self.B, -1))
            c = self.pick(lpc + self.boundary_logw(s, a, b, left, right, ka), bad.all(-1))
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
