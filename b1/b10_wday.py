"""B10 section 3: the within-day generator W_day (cell design 3.1) and W_day-seg (piece design 3.4).

One day = a short token sequence (causal):
  cell: slot 0 day token t;  slots 1..8 the 8 segments in time order (low: q in the deficit bounds, high: share of the
        remaining excess; the last low / high of the day is not drawn -> masked target)
  seg:  slot 0 day token;  slots 1..8 the pieces (maximal same-state runs inside the day) in time order;
        slots 9..16 the 8 segments (within-piece split; last segment of a piece not drawn)
Every slot carries the day context, its own segment / piece context (incl. run coordinates from the whole state
sequence: total run length, index in the run, segments to the run end) and what the earlier slots fixed
(R_D, R_E, bounds, previous value). Features at slot k use only tokens before k, so the same builder serves teacher-forced
training (real values) and sampling (partial values).
Models: 'tf' AR Transformer (<= 0.5M params) / 'mlp' (no within-day generated inputs). Tokens: 32 coarse x 32 fine (Bins2).
Selection by holdout CE; unigram (train histogram) baseline; 'tf' without run coordinates for the one-number ablation.
python -m b1.b10_wday DESIGN      DESIGN in cell seg -> b1/out/b10_wday_{DESIGN}_{tf|mlp|tfnorun}.pt, b1/out/b10_wday_{DESIGN}.json
"""
import json
import math
import os
import pickle
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from b1.b10core import NB, U, encode_day, encode_day_seg, pieces, site10
from b1.prep import OUT

dev = os.environ.get('B1_DEV', 'cuda' if torch.cuda.is_available() else 'cpu')
EPS = 1e-3
NS = {'cell': 9, 'seg': 17}
# token types: 0 day t, 1 low cell, 2 high cell, 3 low piece, 4 high piece, 5 low within-piece, 6 high within-piece
BINKEY = {'cell': {0: 't', 1: 'ql', 2: 'qh'}, 'seg': {0: 't', 3: 'Pl', 4: 'Ph', 5: 'sl', 6: 'sh'}}
NTYPE = 7


# ------------------------------------------------------------------ day context
def run_coords(c):
    """c (n,) -> total run length, 1-based index in the run, segments left to the run end (all per position)."""
    n = len(c)
    tot, idx, rem = np.zeros(n), np.zeros(n), np.zeros(n)
    s = 0
    for j in range(1, n + 1):
        if j == n or c[j] != c[s]:
            L = j - s
            tot[s:j] = L
            idx[s:j] = np.arange(1, L + 1)
            rem[s:j] = L - np.arange(1, L + 1)
            s = j
    return tot, idx, rem


def year_ctx(q, dm, c, V3prev=None):
    """per-day context arrays for one year. dm (nd,) daily means; c (nd*8,) states. V3prev: real 3 h values (training) used
    for the previous-day tail; in sampling the tail is filled in as days are generated."""
    nd = len(dm)
    tot, idx, rem = run_coords(c)
    j6 = np.minimum(np.arange(nd) // 6, len(q['h'][144]['V']) - 1)
    ang = q['doya'][np.arange(nd) * 24 + 12]
    C = dict(m=dm, mp=np.r_[dm[:1], dm[:-1]], mn=np.r_[dm[1:], dm[-1:]], m6=q['h'][144]['V'][j6], s6=q['given'][j6, 0], ang=ang,
             c=c.reshape(nd, 8), rl=tot.reshape(nd, 8), ri=idx.reshape(nd, 8), rr=rem.reshape(nd, 8), first=(np.arange(nd) == 0).astype(float))
    pl = np.zeros((nd, 2))
    if V3prev is not None:
        x = V3prev.reshape(nd, 8)
        pl[1:] = x[:-1, 6:]
    C['pl2'] = pl
    return C


def cat_ctx(cs):
    return {k: np.concatenate([c[k] for c in cs]) for k in cs[0]}


def to_t(C):
    return {k: torch.tensor(v, dtype=torch.long if k == 'c' else torch.float32, device=dev) for k, v in C.items()}


# ------------------------------------------------------------------ features (torch, batch N days)
NF_DAY = 14
NF_SLOT = 34


def day_feats(C, DM):
    m = C['m']
    nL = C['c'].sum(1).float()
    net = 8 * (m - U)
    Dlo = torch.where(nL == 8, -net, torch.clamp(-net, min=0.))
    Dhi = torch.where(nL == 8, -net, DM * nL)
    lg = lambda x: torch.log(x.clamp_min(.1) / U)
    f = torch.stack([lg(m), net / 16, nL / 8, Dlo / 8, Dhi / (8 * DM), lg(C['mp']), lg(C['mn']), (C['m6'] - 5) / 3, C['s6'] / 3,
                     torch.sin(C['ang']), torch.cos(C['ang']), (C['pl2'][:, 0] - 5) / 3, (C['pl2'][:, 1] - 5) / 3, C['first']], 1)
    return f, nL, net, Dlo, Dhi


def seg_static(C, j):
    """static features of segment j (N, 17): c, pos one-hot (8), hour x doy (4), run coords (3), last-of-day flag later."""
    N = C['m'].shape[0]
    c = C['c'][:, j].float()
    pos = torch.zeros(N, 8, device=C['m'].device)
    pos[:, j] = 1
    ha = 2 * math.pi * (3 * j + 1.5) / 24
    hd = torch.stack([math.sin(ha) * torch.sin(C['ang']), math.sin(ha) * torch.cos(C['ang']), math.cos(ha) * torch.sin(C['ang']),
                      math.cos(ha) * torch.cos(C['ang'])], 1)
    rc = torch.stack([torch.log(C['rl'][:, j]) / 4, torch.log(C['ri'][:, j]) / 4, torch.log1p(C['rr'][:, j]) / 4], 1)
    return torch.cat([c[:, None], pos, hd, rc], 1)


def build(design, C, v, D, T=None, DM=4.293, norun=False, mlp=False):
    """C: day context (torch), v (N, 8) values (real or partial: only entries before the slot are read), D (N,) day deficit
    (real or sampled), T (N, 8) piece totals by piece index (seg design). Returns X (N, S, NF_DAY + NF_SLOT), typ (N, S)
    token type of each slot (-1 = nothing drawn)."""
    N = v.shape[0]
    S = NS[design]
    df, nL, net, Dlo, Dhi = day_feats(C, DM)
    E = net + D
    c = C['c']
    X = torch.zeros(N, S, NF_DAY + NF_SLOT, device=v.device)
    typ = torch.full((N, S), -1, dtype=torch.long, device=v.device)
    X[:, :, :NF_DAY] = df[:, None]
    gen_on = 0. if mlp else 1.
    # slot 0: day token
    typ[:, 0] = torch.where((nL > 0) & (nL < 8), 0, -1)
    X[:, 0, NF_DAY] = 1.                                            # slot-kind flag: day
    d = torch.where(c == 1, U - v, torch.zeros_like(v))
    e = torch.where(c == 0, v - U, torch.zeros_like(v))
    prev_v = torch.cat([C['pl2'][:, 1:2], v[:, :7]], 1)
    lows_after = (c.flip(1).cumsum(1).flip(1) - c).float()           # lows after j in the day
    highs_after = ((1 - c).flip(1).cumsum(1).flip(1) - (1 - c)).float()
    if design == 'cell':
        cd = torch.cat([torch.zeros(N, 1, device=v.device), d.cumsum(1)[:, :7]], 1)
        ce_ = torch.cat([torch.zeros(N, 1, device=v.device), e.cumsum(1)[:, :7]], 1)
        RD = D[:, None] - cd
        RE = E[:, None] - ce_
        lo = torch.maximum(torch.full_like(RD, EPS), RD - DM * lows_after)
        hi = torch.minimum(torch.full_like(RD, DM), RD - EPS * lows_after)
        for j in range(8):
            k = 1 + j
            st = seg_static(C, j)
            if norun:
                st[:, -3:] = 0
            low = c[:, j] == 1
            drawn = torch.where(low, lows_after[:, j] > 0, highs_after[:, j] > 0)
            typ[:, k] = torch.where(drawn, torch.where(low, 1, 2), -1)
            g = torch.stack([lows_after[:, j] / 8, highs_after[:, j] / 8,
                             gen_on * RD[:, j] / 8, gen_on * RE[:, j] / 16,
                             gen_on * RD[:, j] / (lows_after[:, j] + low.float()).clamp_min(1) / 4,
                             gen_on * RE[:, j] / (highs_after[:, j] + (~low).float()).clamp_min(1) / 8,
                             gen_on * lo[:, j] / 4, gen_on * hi[:, j] / 4, gen_on * (prev_v[:, j] - 5) / 3 * (j > 0 or 1),
                             gen_on * D / 8, gen_on * E / 16], 1)
            X[:, k, NF_DAY + 1] = 1.
            X[:, k, NF_DAY + 3:NF_DAY + 3 + 16] = st
            X[:, k, NF_DAY + 19:NF_DAY + 30] = g
        return X, typ
    # ---------------- seg design
    pcs = piece_tensors(c)                                           # (N, 8) start, len, state, valid
    ps, pl_, pst, pv = pcs
    lowlen = torch.where((pst == 1) & pv, pl_, torch.zeros_like(pl_)).float()
    Lr = lowlen.flip(1).cumsum(1).flip(1) - lowlen                  # low segments in later low pieces
    nlowp_after = (((pst == 1) & pv).long().flip(1).cumsum(1).flip(1) - ((pst == 1) & pv).long()).float()
    nhighp_after = (((pst == 0) & pv).long().flip(1).cumsum(1).flip(1) - ((pst == 0) & pv).long()).float()
    Tl = torch.where((pst == 1) & pv, T, torch.zeros_like(T))
    Th = torch.where((pst == 0) & pv, T, torch.zeros_like(T))
    RDp = D[:, None] - torch.cat([torch.zeros(N, 1, device=v.device), Tl.cumsum(1)[:, :7]], 1)
    REp = E[:, None] - torch.cat([torch.zeros(N, 1, device=v.device), Th.cumsum(1)[:, :7]], 1)
    plf = pl_.float()
    lo_p = torch.maximum(EPS * plf, RDp - DM * Lr)
    hi_p = torch.minimum(DM * plf, RDp - EPS * Lr)
    prevT = torch.cat([torch.zeros(N, 1, device=v.device), T[:, :7]], 1)
    for k in range(8):
        sl = 1 + k
        valid = pv[:, k]
        low = pst[:, k] == 1
        drawn = valid & torch.where(low, nlowp_after[:, k] > 0, nhighp_after[:, k] > 0)
        typ[:, sl] = torch.where(drawn, torch.where(low, 3, 4), -1)
        j0 = ps[:, k].clamp(0, 7)
        rl = C['rl'].gather(1, j0[:, None])[:, 0]
        ri = C['ri'].gather(1, j0[:, None])[:, 0]
        rr_end = C['rr'].gather(1, (j0 + pl_[:, k] - 1).clamp(0, 7)[:, None])[:, 0]
        rc = torch.stack([torch.log(rl.clamp_min(1)) / 4, torch.log(ri.clamp_min(1)) / 4, torch.log1p(rr_end) / 4], 1)
        if norun:
            rc = rc * 0
        g = torch.stack([valid.float(), low.float(), plf[:, k] / 8, ps[:, k].float() / 8, Lr[:, k] / 8, nlowp_after[:, k] / 4,
                         nhighp_after[:, k] / 4, gen_on * RDp[:, k] / 8, gen_on * REp[:, k] / 16, gen_on * lo_p[:, k] / 8, gen_on * hi_p[:, k] / 8,
                         gen_on * prevT[:, k] / 8, gen_on * D / 8, gen_on * E / 16], 1)
        X[:, sl, NF_DAY + 2] = 1.
        X[:, sl, NF_DAY + 3:NF_DAY + 6] = rc
        X[:, sl, NF_DAY + 6:NF_DAY + 20] = g * valid[:, None].float()
    # segment slots: piece of each segment
    pid = piece_id(c)                                                # (N, 8) piece index of segment j
    Tseg = T.gather(1, pid)
    startj = ps.gather(1, pid)
    lenj = pl_.gather(1, pid)
    jj = torch.arange(8, device=v.device)[None]
    left_in = (startj + lenj - 1 - jj).float()                       # segments after j inside its piece
    xin = torch.where(c == 1, d, e)
    # cumulative inside the piece before j
    cum = torch.zeros(N, 8, device=v.device)
    for j in range(1, 8):
        same = pid[:, j] == pid[:, j - 1]
        cum[:, j] = torch.where(same, cum[:, j - 1] + xin[:, j - 1], torch.zeros_like(cum[:, j]))
    R = Tseg - cum
    lo_s = torch.maximum(torch.full_like(R, EPS), R - DM * left_in)
    hi_s = torch.minimum(torch.full_like(R, DM), R - EPS * left_in)
    for j in range(8):
        sl = 9 + j
        st = seg_static(C, j)
        if norun:
            st[:, -3:] = 0
        low = c[:, j] == 1
        drawn = left_in[:, j] > 0
        typ[:, sl] = torch.where(drawn, torch.where(low, 5, 6), -1)
        g = torch.stack([left_in[:, j] / 8, lenj[:, j].float() / 8, (jj[0, j] - startj[:, j]).float() / 8, gen_on * Tseg[:, j] / 8,
                         gen_on * R[:, j] / 8, gen_on * R[:, j] / (left_in[:, j] + 1) / 4, gen_on * lo_s[:, j] / 4, gen_on * hi_s[:, j] / 4,
                         gen_on * (prev_v[:, j] - 5) / 3, gen_on * D / 8, gen_on * E / 16], 1)
        X[:, sl, NF_DAY + 1] = 1.
        X[:, sl, NF_DAY + 3:NF_DAY + 19] = st
        X[:, sl, NF_DAY + 19:NF_DAY + 30] = g
    return X, typ


def piece_tensors(c):
    """c (N, 8) -> piece start, length, state, valid (each (N, 8), piece-indexed)."""
    N = c.shape[0]
    newp = torch.ones(N, 8, dtype=torch.bool, device=c.device)
    newp[:, 1:] = c[:, 1:] != c[:, :-1]
    pid = newp.long().cumsum(1) - 1
    ps = torch.full((N, 8), 8, dtype=torch.long, device=c.device)
    ps.scatter_reduce_(1, pid, torch.arange(8, device=c.device).expand(N, 8), reduce='amin')
    ln = torch.zeros(N, 8, dtype=torch.long, device=c.device).scatter_add_(1, pid, torch.ones_like(pid))
    st = torch.zeros(N, 8, dtype=torch.long, device=c.device).scatter_(1, pid, c)
    return ps, ln, st, ln > 0


def piece_id(c):
    newp = torch.ones_like(c, dtype=torch.bool)
    newp[:, 1:] = c[:, 1:] != c[:, :-1]
    return newp.long().cumsum(1) - 1


# ------------------------------------------------------------------ models
class TF(nn.Module):
    def __init__(self, S, nf, d=112, L=3, H=4):
        super().__init__()
        self.inp = nn.Linear(nf, d)
        self.pos = nn.Parameter(torch.zeros(S, d))
        self.tre = nn.Embedding(NTYPE + 1, d)
        lay = nn.TransformerEncoderLayer(d, H, 3 * d, 0.1, batch_first=True, norm_first=True, activation='gelu')
        self.enc = nn.TransformerEncoder(lay, L)
        self.hc = nn.ModuleList([nn.Linear(d, NB) for _ in range(NTYPE)])
        self.ec = nn.ModuleList([nn.Embedding(NB, d) for _ in range(NTYPE)])
        self.hf = nn.ModuleList([nn.Linear(d, NB) for _ in range(NTYPE)])
        self.register_buffer('causal', torch.triu(torch.ones(S, S, dtype=torch.bool), 1))
        self.S = S

    def trunk(self, X, typ):
        h = self.inp(X) + self.pos[None, :X.shape[1]] + self.tre(typ.clamp_min(-1) + 1)
        return self.enc(h, mask=self.causal[:X.shape[1], :X.shape[1]])

    def heads(self, h, t, cbin=None):
        lc = self.hc[t](h)
        if cbin is None:
            return lc
        return lc, self.hf[t](h + self.ec[t](cbin))


class MLP(nn.Module):
    def __init__(self, S, nf, d=256):
        super().__init__()
        self.S = S
        self.net = nn.Sequential(nn.Linear(nf + S, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU())
        self.tre = nn.Embedding(NTYPE + 1, d)
        self.hc = nn.ModuleList([nn.Linear(d, NB) for _ in range(NTYPE)])
        self.ec = nn.ModuleList([nn.Embedding(NB, d) for _ in range(NTYPE)])
        self.hf = nn.ModuleList([nn.Linear(d, NB) for _ in range(NTYPE)])

    def trunk(self, X, typ):
        N, S, _ = X.shape
        sl = torch.eye(self.S, device=X.device)[None, :S].expand(N, S, self.S)
        return self.net(torch.cat([X, sl], -1)) + self.tre(typ.clamp_min(-1) + 1)

    def heads(self, h, t, cbin=None):
        lc = self.hc[t](h)
        if cbin is None:
            return lc
        return lc, self.hf[t](h + self.ec[t](cbin))


def nparams(m):
    return sum(p.numel() for p in m.parameters())


# ------------------------------------------------------------------ data
def real_data(seqs, design, bins, DM):
    """context, values, D, piece totals, targets (coarse, fine per slot; -100 where nothing)."""
    cs, V, Ds, Ts, TC, TF_ = [], [], [], [], [], []
    S = NS[design]
    for q in seqs:
        nd = q['ndays']
        v3 = q['h'][3]['V'][:nd * 8].astype(float)
        c = (v3 < U).astype(int)
        cs.append(year_ctx(q, v3.reshape(nd, 8).mean(1), c, v3))
        x = v3.reshape(nd, 8)
        V.append(x)
        tc = np.full((nd, S), -100)
        tf = np.full((nd, S), -100)
        T = np.zeros((nd, 8))
        Dd = np.zeros(nd)
        for i in range(nd):
            if design == 'cell':
                en = encode_day(x[i], DM)
                Dd[i] = en['D']
                items = [(0, 0, en['t'])] + [(1 + j, 1 if en['c'][j] else 2, en['q'][j]) for j in range(8)]
            else:
                en = encode_day_seg(x[i], DM)
                Dd[i] = en['D']
                items = [(0, 0, en['t'])]
                xin = np.where(en['c'] == 1, U - x[i], x[i] - U)
                for k, (s, l, st) in enumerate(en['pcs']):
                    T[i, k] = xin[s:s + l].sum()
                    items.append((1 + k, 3 if st else 4, en['P'][k]))
                items += [(9 + j, 5 if en['c'][j] else 6, en['qs'][j]) for j in range(8)]
            for sl, t, val in items:
                if np.isfinite(val):
                    cc, ff = bins[BINKEY[design][t]].cf(np.array([np.clip(val, 0, 1)]))
                    tc[i, sl], tf[i, sl] = cc[0], ff[0]
        Ds.append(Dd)
        Ts.append(T)
        TC.append(tc)
        TF_.append(tf)
    return to_t(cat_ctx(cs)), *(torch.tensor(np.concatenate(a), dtype=torch.float32 if k < 3 else torch.long, device=dev)
                                for k, a in enumerate((V, Ds, Ts, TC, TF_)))


def loss_of(net, X, typ, tc, tf, reduce=True):
    h = net.trunk(X, typ)
    tot, n = 0., 0
    per = {}
    for t in range(NTYPE):
        m = (typ == t) & (tc >= 0)
        if not m.any():
            continue
        lc, lf = net.heads(h[m], t, tc[m])
        a = Fn.cross_entropy(lc, tc[m], reduction='sum')
        b = Fn.cross_entropy(lf, tf[m], reduction='sum')
        tot = tot + a + b
        n += int(m.sum())
        per[t] = (float((a + b).detach()), int(m.sum()))
    return tot / max(n, 1), per, n


def unigram(trc, trf, typ_tr, hoc, hof, typ_ho):
    """CE per token of the train histogram (coarse, then fine given coarse), add-0.5 smoothing."""
    tot, n = 0., 0
    per = {}
    for t in range(NTYPE):
        mt = (typ_tr == t) & (trc >= 0)
        mh = (typ_ho == t) & (hoc >= 0)
        if not mh.any():
            continue
        hc = torch.bincount(trc[mt], minlength=NB).float() + .5
        pc = hc / hc.sum()
        hf = torch.zeros(NB, NB, device=trc.device).index_put_((trc[mt], trf[mt]), torch.ones(int(mt.sum()), device=trc.device), accumulate=True) + .5
        pf = hf / hf.sum(1, keepdim=True)
        ce = -(torch.log(pc[hoc[mh]]) + torch.log(pf[hoc[mh], hof[mh]])).sum()
        tot += float(ce)
        n += int(mh.sum())
        per[t] = float(ce) / int(mh.sum())
    return tot / n, per


def train_one(design, kind, data_tr, data_ho, DM, steps=int(os.environ.get("B10_STEPS", 6000)), norun=False, seed=0):
    torch.manual_seed(seed)
    S = NS[design]
    nf = NF_DAY + NF_SLOT
    net = (TF(S, nf) if kind == 'tf' else MLP(S, nf)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 3e-4 if kind == 'tf' else 1e-3, weight_decay=0.01)
    Ctr, Vtr, Dtr, Ttr, tctr, tftr = data_tr
    Cho, Vho, Dho, Tho, tcho, tfho = data_ho
    mlp = kind == 'mlp'
    Xtr, typtr = build(design, Ctr, Vtr, Dtr, Ttr, DM, norun, mlp)
    Xho, typho = build(design, Cho, Vho, Dho, Tho, DM, norun, mlp)
    N = len(Xtr)
    best, bst, bstep, log = 1e9, None, 0, []
    tbest, tsd, tstep = {}, {}, {}                                     # per token type: best holdout CE, state, step
    for it in range(1, steps + 1):
        b = torch.randint(0, N, (256,), device=dev)
        l, _, _ = loss_of(net, Xtr[b], typtr[b], tctr[b], tftr[b])
        opt.zero_grad()
        l.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if it % 100 == 0:
            net.eval()
            with torch.no_grad():
                lh, per, _ = loss_of(net, Xho, typho, tcho, tfho)
            net.train()
            log.append((it, float(l), float(lh)))
            if float(lh) < best:
                best, bstep = float(lh), it
                bst = {k: v.clone() for k, v in net.state_dict().items()}
            for t, (a, k) in per.items():
                if a / k < tbest.get(t, 1e9):
                    tbest[t], tstep[t] = a / k, it
                    tsd[t] = {kk: v.clone() for kk, v in net.state_dict().items()}
    net.load_state_dict(bst)
    net.eval()
    with torch.no_grad():
        lh, per, n = loss_of(net, Xho, typho, tcho, tfho)
    net.sd_by_type = tsd
    return net, dict(holdout_ce=float(lh), per_type={t: a / k for t, (a, k) in per.items()}, step=bstep, nparam=nparams(net), n_tokens=n,
                     per_type_best=tbest, per_type_step=tstep, per_type_n={t: k for t, (a, k) in per.items()}, log=log[::5])


def main():
    design = sys.argv[1]
    t0 = time.time()
    from b1.b4_prep import load
    D = load()
    tr, ho = D['yr_tr'], D['yr_ho']
    DM = site10()['DM']
    bins = pickle.load(open(f'{OUT}/b10_bins.pkl', 'rb'))
    dtr = real_data(tr, design, bins, DM)
    dho = real_data(ho, design, bins, DM)
    print(design, 'data', len(dtr[1]), len(dho[1]), f'{time.time() - t0:.0f}s', flush=True)
    R = dict(design=design)
    _, typtr = build(design, dtr[0], dtr[1], dtr[2], dtr[3], DM)
    _, typho = build(design, dho[0], dho[1], dho[2], dho[3], DM)
    # sanity: the builder's token types agree with the encoder's targets
    R['type_mismatch'] = int(((typtr >= 0) != (dtr[4] >= 0)).sum() + ((typho >= 0) != (dho[4] >= 0)).sum())
    R['unigram'], R['unigram_per_type'] = unigram(dtr[4], dtr[5], typtr, dho[4], dho[5], typho)
    hc, hf = {}, {}
    for t in range(NTYPE):
        mt = (typtr == t) & (dtr[4] >= 0)
        if mt.any():
            c_, f_ = dtr[4][mt], dtr[5][mt]
            hc[t] = (torch.bincount(c_, minlength=NB).float() + .5).cpu()
            hf[t] = (torch.zeros(NB, NB, device=c_.device).index_put_((c_, f_), torch.ones(len(c_), device=c_.device), accumulate=True) + .5).cpu()
    torch.save(dict(hc=hc, hf=hf), f'{OUT}/b10_wday_{design}_hist.pt')
    print(design, 'unigram', R['unigram'], 'type mismatch', R['type_mismatch'], flush=True)
    for nm in (sys.argv[2].split(',') if len(sys.argv) > 2 else ('tf', 'mlp', 'tfnorun')):
        kind, norun = nm.replace('norun', ''), nm.endswith('norun')
        net, r = train_one(design, kind, dtr, dho, DM, norun=norun)
        R[nm] = r
        torch.save(dict(sd=net.state_dict(), sd_by_type=net.sd_by_type, kind=kind, norun=norun, design=design), f'{OUT}/b10_wday_{design}_{nm}.pt')
        print(design, nm, 'holdout CE', round(r['holdout_ce'], 4), 'step', r['step'], 'params', r['nparam'], f'{time.time() - t0:.0f}s', flush=True)
        json.dump(dict(R, sec=time.time() - t0), open(f'{OUT}/b10_wday_{design}_{nm}.json', 'w'), indent=1, default=float)


def load_wday(design, small=False):
    """per token type the best of: Transformer (its best checkpoint for that type), MLP (same), input-free histogram,
    by holdout CE of that type (as B6's per-level Transformer vs histogram selection)."""
    S, nf = NS[design], NF_DAY + NF_SLOT
    R = {nm: json.load(open(f'{OUT}/b10_wday_{design}_{nm}.json')) for nm in ('tf', 'mlp')}
    uni = R['tf']['unigram_per_type']
    choice, nets = {}, {}
    force = os.environ.get('B10_WNAME')
    for t in uni:
        cands = {'hist': uni[t]}
        for nm in ('tf', 'mlp'):
            pb = R[nm][nm].get('per_type_best', {})
            if t in pb:
                cands[nm] = pb[t]
        if force:
            cands = {force: cands.get(force, 0.)}
        choice[int(t)] = min(cands, key=cands.get)
    ck = {nm: torch.load(f'{OUT}/b10_wday_{design}_{nm}.pt', map_location=dev) for nm in ('tf', 'mlp') if nm in choice.values()}
    for t, nm in choice.items():
        if nm == 'hist':
            continue
        c = ck[nm]
        net = (TF(S, nf) if nm == 'tf' else MLP(S, nf)).to(dev)
        net.load_state_dict(c.get('sd_by_type', {}).get(t, c.get('sd_by_type', {}).get(str(t), c['sd'])))
        net.eval()
        net.kind = nm
        nets[t] = net
    h = torch.load(f'{OUT}/b10_wday_{design}_hist.pt', map_location=dev)
    sm = None
    if small:
        from b1.b10_small import load_small
        sm = load_small(dev)
        for t in (0, 3, 4):
            if t in choice:
                choice[t] = 'small'
    comp = Composite(design, choice, nets, {t: v.to(dev) for t, v in h['hc'].items()}, {t: v.to(dev) for t, v in h['hf'].items()}, sm)
    return comp, {str(t): v for t, v in choice.items()}


class Composite:
    """per-type W_day: trunk(X_tf, X_mlp, typ) once per distinct network; heads per type; 'hist' types ignore inputs."""

    def __init__(self, design, choice, nets, hc, hf, small=None):
        self.design, self.choice, self.nets, self.hc, self.hf = design, choice, nets, hc, hf
        self.norun = False
        self.small = small                      # -c variant: coarse-only small models for the day / piece tokens
        self.SMAP = {0: 'day', 3: 'Pl', 4: 'Ph'}

    def _small_logits(self, slot, t, rows):
        C = self._C
        nL = C['c'].sum(1)
        oh = torch.nn.functional.one_hot(nL, 9).float()
        X = torch.cat([oh, torch.log(C['m'].clamp_min(.1) / U)[:, None]], 1)
        if t in (3, 4):
            ps, pl_, pst, pv = piece_tensors(C['c'])
            k = slot - 1
            j0 = ps[:, k].clamp(0, 7)
            rl = C['rl'].gather(1, j0[:, None])[:, 0]
            X = torch.cat([X, (pl_[:, k].float() / 8)[:, None], (torch.log(rl.clamp_min(1)) / 4)[:, None]], 1)
        return torch.log_softmax(self.small[self.SMAP[t]](X[rows]), -1)

    def trunk(self, C, v, D, T, DM, typ_only=False):
        self._C = C
        X, typ = build(self.design, C, v, D, T, DM, False, False)
        Xm = None
        H = {}
        for t, net in self.nets.items():
            if net.kind == 'mlp':
                if Xm is None:
                    Xm, _ = build(self.design, C, v, D, T, DM, False, True)
                H[t] = net.trunk(Xm, typ)
            else:
                H[t] = net.trunk(X, typ)
        return H, typ

    def draw(self, H, slot, t, rows, gen, logw=None):
        """coarse / fine indices for rows (bool) at a slot of type t."""
        n = int(rows.sum())
        if self.small is not None and t in self.SMAP:
            lc = self._small_logits(slot, t, rows)
            if logw is not None:
                lc = lc + logw[rows].float()
            c = torch.multinomial(torch.softmax(lc, -1), 1, generator=gen).squeeze(1)
            f = torch.randint(0, NB, (n,), device=lc.device, generator=gen)
            return c, f
        if t in self.nets:
            net = self.nets[t]
            h = H[t][:, slot][rows]
            lc = torch.log_softmax(net.heads(h, t), -1)
        else:
            lc = torch.log(self.hc[t] / self.hc[t].sum())[None].expand(n, -1)
        if logw is not None:
            lc = lc + logw[rows].float()
        c = torch.multinomial(torch.softmax(lc, -1), 1, generator=gen).squeeze(1)
        if t in self.nets:
            _, lf = self.nets[t].heads(h, t, c)
            pf = torch.softmax(lf, -1)
        else:
            pf = self.hf[t][c] / self.hf[t][c].sum(1, keepdim=True)
        f = torch.multinomial(pf, 1, generator=gen).squeeze(1)
        return c, f


if __name__ == '__main__':
    main()
