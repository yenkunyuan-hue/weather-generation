"""The last stage, 3 h -> 1 h: amplitude A_r and the conditions of the residual diffusion (the diffusion net itself: b19_dr).
f = mean-preserving cubic line through the 3-h means (b19_dr.interp_means); relative parts d = v / V3 - 1 (0 where V3 = 0),
g = f / max(V3, 0.1) - 1, residual r = d - g. A_r = RMS over each 6-h block of r, A_I = the same of g.
  AR-A   amplitude net: starts from the old amplitude net (b13_train low, _A6); target A_r (bins refitted on the training A_r), new input A_I
  AR-D   diffusion net: starts from DR-c (b19_dr), its amplitude channel replaced by A_r
Both: a third of their original lr, 1000 steps, holdout loss at 0 / 500 / 1000.
python -m b1.b21_ar     -> b1/out/b21/ar/AR-A@STEP.pt, AR-D@STEP.pt"""
import json
import os
import time

import numpy as np
import torch

import b1.b13_train as T
import b1.b19_dr as DR
import b1.b20_lib as L
from b1.b2core import A6_EPS, Bins2
from b1.b9_low import build9
from b1.prep import OUT

dev = 'cuda'
SM = bool(os.environ.get('B21_SMOKE'))
AD = f'{OUT}/b21/ar' + ('/smk' if SM else '')
STEPS = (4, 8) if SM else (500, 1000)


# ------------------------------------------------------------------ parts of one series
def parts_np(v, V3):
    """v hourly (n), V3 3-h means (n / 3) -> f, d, g, r (n), A_r, A_I (n // 6)."""
    V3 = np.asarray(V3, np.float64)
    n = len(V3) * 3
    v = np.asarray(v, np.float64)[:n]
    f = DR.interp_means(V3, 3, 'cubic')
    V3r = np.repeat(V3, 3)
    d = np.where(V3r > 0, v / np.where(V3r > 0, V3r, 1) - 1, 0.)
    g = DR.gline(f, V3r)
    r = d - g
    n6 = n // 6
    rms = lambda x: np.sqrt((x[:n6 * 6].reshape(n6, 6) ** 2).mean(1))
    return f, d, g, r, rms(r), rms(g)


def lnorm(x, st):
    return (np.log(np.asarray(x) + A6_EPS) - st[0]) / st[1]


# ------------------------------------------------------------------ amplitude model
def mod_seqs(seqs):
    out = []
    for q in seqs:
        _, _, _, _, ar, ai = parts_np(q['v'], q['h'][3]['V'])
        n6 = len(q['b3']['A6'])
        ar, ai = np.pad(ar, (0, max(n6 - len(ar), 0)), mode='edge')[:n6], np.pad(ai, (0, max(n6 - len(ai), 0)), mode='edge')[:n6]
        b3 = dict(q['b3'])
        tok = dict(b3['tok'])
        tok['A6'] = dict(x=ar, ok=np.ones(n6, bool))
        b3['tok'], b3['A6'] = tok, ar
        q2 = dict(q)
        q2['b3'], q2['_ai'] = b3, ai
        out.append(q2)
    return out


def build_ar(ts, typ, b, i, m, st, drop=None, a6=(0., 1.)):
    out = build9(ts, typ, b, i, m, st, drop, a6)
    L.CV['v'] = None
    if typ == 'A6':
        ii = torch.as_tensor(i, device=b.device)
        ii = ii.expand(len(b)) if ii.dim() == 0 else ii
        L.CV['v'] = ts.AI[b, ii.clamp(max=ts.AI.shape[1] - 1)]
    return out


def train_amp():
    os.makedirs(AD, exist_ok=True)
    f_out = f'{AD}/AR-A.json'
    if os.path.exists(f_out):
        return json.load(open(f_out))
    t0 = time.time()
    K = T.kref()
    S = T.site_data('Kasso')
    S2 = dict(S, tr=mod_seqs(S['tr']), ho=mod_seqs(S['ho']))
    ar_tr = np.concatenate([q['b3']['A6'] for q in S2['tr']])
    ai_tr = np.concatenate([q['_ai'] for q in S2['tr']])
    ARN = (float(np.log(ar_tr + A6_EPS).mean()), float(np.log(ar_tr + A6_EPS).std()))
    AIN = (float(np.log(ai_tr + A6_EPS).mean()), float(np.log(ai_tr + A6_EPS).std()))
    a6_tr = np.concatenate([q['b3']['tok']['A6']['x'] for q in S['tr']])
    bins = Bins2(ar_tr)
    sd0 = T.site_data
    T.site_data = lambda nm: S2
    K['d'] = dict(K['d'], bins6=dict(K['d']['bins6'], A6=bins), a6=ARN)
    Tr, Ho = T.LowData(['Kasso'], [0], 'tr'), T.LowData(['Kasso'], [0], 'ho')
    T.site_data = sd0
    for D_, seqs in ((Tr, S2['tr']), (Ho, S2['ho'])):
        n6 = D_.ts.A6.shape[1]
        D_.ts.AI = torch.tensor(np.stack([np.pad(lnorm(q['_ai'], AIN), (0, n6 - len(q['_ai']))) for q in seqs]), dtype=torch.float32, device=dev)
    T.BUILD['f'] = build_ar
    ck = torch.load(T.tag('K', 'low', 'K', 0) + '_A6.pt', map_location=dev, weights_only=False)
    net = L.cnt_from(ck['net'], ck['nsite'], ck['site0'])
    net.nb.weight.requires_grad_(False)
    ps = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(ps, lr=T.LR['low'] / 3, weight_decay=.01)
    gen = torch.Generator(device=dev).manual_seed(1)
    torch.manual_seed(0)
    log = [dict(step=0, ce=float(T.low_full(net, Ho, 'A6')))]
    print('AR-A', log[-1], 'A_r mean / A6 mean (train)', float(ar_tr.mean() / a6_tr.mean()), 'ARN', ARN, 'AIN', AIN, flush=True)
    for it in range(1, STEPS[1] + 1):
        net.train()
        a, b, _ = T.low_ce(net, Tr, 'A6', 256, gen, True)
        opt.zero_grad(set_to_none=True)
        (a + b).backward()
        torch.nn.utils.clip_grad_norm_(ps, 1.)
        opt.step()
        if it in STEPS:
            log.append(dict(step=it, ce=float(T.low_full(net, Ho, 'A6')), sec=time.time() - t0))
            print('AR-A', log[-1], flush=True)
            torch.save(dict(net={k: v.detach().cpu() for k, v in net.state_dict().items()}, nsite=ck['nsite'], site0=ck['site0'], bins=bins,
                            ARN=ARN, AIN=AIN), f'{AD}/AR-A@{it}.pt')
    o = dict(log=log, ARN=ARN, AIN=AIN, ratio_ar_a6=float(ar_tr.mean() / a6_tr.mean()), head='kept (bins refitted by the same quantile rule)',
             sec=time.time() - t0)
    json.dump(o, open(f_out, 'w'), indent=1)
    return o


def train_df(ARN):
    f_out = f'{AD}/AR-D.json'
    if os.path.exists(f_out):
        return json.load(open(f_out))
    import copy
    from b1.df import NCOND, loss_fn
    t0 = time.time()
    Tr = DR.Data('tr', 'cubic')
    Ho = DR.Data('ho', 'cubic', [float(s) for s in Tr.sd])
    for D_ in (Tr, Ho):
        x, nh = D_.x.numpy().astype(np.float64), D_.nh.numpy()
        c = D_.c.numpy()
        for i in range(len(x)):
            n = int(nh[i]) // 6 * 6
            ar = np.sqrt((x[i, 0, :n].reshape(-1, 6) ** 2).mean(1))
            ch = np.repeat(lnorm(ar, ARN), 6)
            c[i, NCOND, :n] = ch
            c[i, NCOND, n:] = ch[-1]
        D_.c = torch.tensor(c)
    hold = T.df_hold_set(Ho)
    net, ck = DR.load_dr(f'{DR.MD}/DR-c.pt')
    net.train()
    ema = copy.deepcopy(net).eval()
    ps = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(ps, lr=DR.LR, weight_decay=.01)
    gen = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    log = [dict(step=0, main=T.df_hl(ema, hold, 0))]
    print('AR-D', log[-1], 'sd', [float(s) for s in Tr.sd], flush=True)
    for it in range(1, STEPS[1] + 1):
        x, c, km, s = Tr.crops(128, gen)
        net.site = s
        loss = loss_fn(net, x, c, km)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
        net.site = None
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), net.parameters()):
                pe.lerp_(p, 1 - .995)
        if it in STEPS:
            log.append(dict(step=it, main=T.df_hl(ema, hold, 0), sec=time.time() - t0))
            print('AR-D', log[-1], flush=True)
            torch.save(dict(net=ema.state_dict(), nsite=ck['nsite'], site0=ck['site0'], sd=[float(s) for s in Tr.sd], kind='cubic', ARN=ARN), f'{AD}/AR-D@{it}.pt')
    o = dict(log=log, start='DR-c (b1/out/b19/m/DR-c.pt)', sec=time.time() - t0)
    json.dump(o, open(f_out, 'w'), indent=1)
    return o


# ------------------------------------------------------------------ generation
def amp_net(step):
    A = torch.load(f'{AD}/AR-A@{step}.pt', map_location=dev, weights_only=False)
    n = L.cnt_from(A['net'], A['nsite'], A['site0']).eval()
    mid = torch.tensor((A['bins'].fe[:, :-1] + A['bins'].fe[:, 1:]) / 2, dtype=torch.float32, device=dev)
    return n, mid, A['ARN'], A['AIN']


def ai_feat(X3, i, AIN, back=48):
    """X3 (B, k) known 3-h means -> normalised A_I of 6-h block i (B,); f on the window [2 i - back, k) (cubic end effects decay
    by ~0.27 per knot, so the window changes f only negligibly)."""
    k0 = max(0, 2 * i - back)
    x = X3[:, k0:].double().cpu().numpy()
    f = DR.interp_means(x, 3, 'cubic')
    V3r = np.repeat(x, 3, axis=1)
    g = f / np.maximum(V3r, DR.VMIN) - 1
    a = 6 * i - 3 * k0
    a = np.sqrt((g[:, a:a + 6] ** 2).mean(1))
    return torch.tensor(lnorm(a, AIN), dtype=torch.float32, device=dev)


if __name__ == '__main__':
    a = train_amp()
    train_df(tuple(a['ARN']))
