"""B1 generation: AR top-down (all sequences in parallel, token by token) and DF sampling on the 3 h skeleton."""
import numpy as np
import torch

from b1.core import KINDS, NB, NS, SPL, TState, build, children, n_of, run_len
from b1.df import hourly_cond, project, sample

GROUPS = [[0], [1, 2], [3], [4], [5], [6, 7]]


class Decoder:
    def __init__(self, st, dev):
        self.e = torch.tensor(st.edges, dtype=torch.float32, device=dev)
        self.o = torch.tensor(st.outer, dtype=torch.float32, device=dev)

    def __call__(self, b, s, j, gen):
        e = self.e[s, j]
        u = torch.rand(b.shape, device=b.device, generator=gen)
        x = e[b] + u * (e[b + 1] - e[b])
        pick = torch.randint(0, self.o.shape[-1], b.shape, device=b.device, generator=gen)
        x = torch.where(b == 0, self.o[s, j, 0][pick], x)
        return torch.where(b == NB - 1, self.o[s, j, 1][pick], x)


@torch.no_grad()
def gen_ar(net, seqs, st, nsamp, upto, seed, dev, temp=1.0):
    """seqs: real eval sequences (given quantities are taken from them). Returns TState with generated kinds and
    the per-(split, var) histogram of sampled bins."""
    rep = [q for q in seqs for _ in range(nsamp)]
    ts = TState(rep, st, dev, real=False)
    for col, nm in ((0, 'V'), (1, 'E')):
        ts.hk[144][..., col] = torch.tensor(np.stack([q['h'][144][nm] for q in rep]), dtype=torch.float32, device=dev)
    B = len(rep)
    gen = torch.Generator(device=dev).manual_seed(seed)
    dec = Decoder(st, dev)
    hist = torch.zeros(NS, 2, NB, device=dev)
    ent = torch.zeros(NS, 2, device=dev)
    bb = torch.arange(B, device=dev)
    H = int(ts.nh.max())
    for grp in GROUPS:
        if grp[0] >= upto:
            break
        if grp[0] == 3:
            V24 = ts.hk[24][..., 0].cpu().numpy()
            ts.run = torch.tensor(np.stack([run_len(V24[n], rep[n]['doyi'][::24], st.med24) for n in range(B)]),
                                  dtype=torch.float32, device=dev)
        npar = n_of(SPL[grp[0]][1], H)
        for i in range(npar):
            for s in grp:
                name, kp, ka, kb, w = SPL[s]
                ii = torch.full((B,), i, device=dev)
                (ka_, ia), (kb_, ib) = children(s, i)
                P = ts.hk[kp][:, i]
                fw = None
                for var in (0, 1):
                    vv = torch.full((B,), var, device=dev)
                    x, role, m, c = build(ts, s, bb, ii, vv, fw)
                    lo = net(x, role, m, c, s, vv) / temp
                    pr = torch.softmax(lo, -1)
                    b = torch.multinomial(pr, 1, generator=gen).squeeze(1)
                    hpr = -(pr * torch.log(pr.clamp_min(1e-12))).sum(-1)
                    f = dec(b, s, var, gen)
                    A, Bc = ts.hk[ka_][:, ia], ts.hk[kb_][:, ib]
                    if var == 0:
                        ok = P[:, 0] > 0
                        f = torch.where(ok, f, torch.full_like(f, w))
                        hist[s, 0] += torch.bincount(b[ok], minlength=NB)
                        ent[s, 0] += hpr[ok].sum()
                        ts.hk[ka_][:, ia, 0] = f * P[:, 0] / w
                        ts.hk[kb_][:, ib, 0] = (1 - f) * P[:, 0] / (1 - w)
                        ts.hk[ka_][:, ia, 3] = ts.hk[kb_][:, ib, 3] = (f - w).abs()
                        fw = f
                    else:
                        r = torch.where(P[:, 2] > 0, A[:, 2] / P[:, 2].clamp_min(1e-6), torch.zeros_like(f))
                        ok = (A[:, 2] > 0) & (Bc[:, 2] > 0) & (P[:, 1] > 0)
                        f = torch.where(ok, f, r)
                        hist[s, 1] += torch.bincount(b[ok], minlength=NB)
                        ent[s, 1] += hpr[ok].sum()
                        ts.hk[ka_][:, ia, 1] = f * P[:, 1]
                        ts.hk[kb_][:, ib, 1] = (1 - f) * P[:, 1]
                        ts.hk[ka_][:, ia, 4] = ts.hk[kb_][:, ib, 4] = torch.where(ok, (f - r).abs(), torch.zeros_like(f))
    return ts, rep, hist.cpu().numpy(), (ent / hist.sum(-1).clamp_min(1)).cpu().numpy()


def real_state(seqs, nsamp, st, dev):
    rep = [q for q in seqs for _ in range(nsamp)]
    return TState(rep, st, dev, real=True), rep


@torch.no_grad()
def gen_df(net, ts, rep, sd, eta, seed, dev, chunk=8, steps=100):
    """hourly v, ghi (B, H) numpy from the 3 h skeleton in ts."""
    H = int(ts.nh.max())
    cs = torch.tensor(np.stack([q['cs'][:H] for q in rep]), dtype=torch.float32, device=dev)
    cond = hourly_cond(ts.hk, ts.doya[:, :H], ts.hoda[:, :H], ts.knob, cs)
    gen = torch.Generator(device=dev).manual_seed(seed)
    out_v, out_g = [], []
    for a in range(0, len(rep), chunk):
        d, dk = sample(net, cond[a:a + chunk], cs[a:a + chunk], sd, steps, eta, gen)
        X = ts.hk[3][a:a + chunk, :H // 3]
        V3 = X[..., 0].repeat_interleave(3, 1)
        k3 = torch.where(X[..., 2] > 0, X[..., 1] / X[..., 2].clamp_min(1e-6), torch.zeros_like(X[..., 1])).repeat_interleave(3, 1)
        out_v.append((V3 * (1 + d)).cpu().numpy())
        out_g.append((k3 * (1 + dk) * cs[a:a + chunk]).cpu().numpy())
    return np.concatenate(out_v), np.concatenate(out_g)


def hourly_from_ar(ts):
    X = ts.hk[1]
    return X[..., 0].cpu().numpy(), X[..., 1].cpu().numpy()


def levels_np(ts):
    return {K: ts.hk[K].cpu().numpy() for K in KINDS}
