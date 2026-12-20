"""B20 training: W3-W5 of the K lower chain (S1's checkpoints) fine-tuned with their CE only, the pattern input replaced as in b20_lib;
count splits (C24 / C24s: after W3 and W4; C12: after W4) trained from scratch on real training-year pairs (teacher forcing).
Count-split inputs use the generation representation: the real children quantised to the value of their real W token
(2 p sigmoid(mu + sigma z_token)), parent and neighbours as in the W inputs (real in training).
Count-split mask: sum consistent; C24 / C12 also both children feasible (4.47 rule). A real target that the quantised children make
infeasible falls back to the sum-only mask (counted).
lr: W nets = K's low lr / 3; count splits (new) 1e-3. Up to 6000 steps (12000 if the holdout is still dropping); checkpoints every 250
steps to 2000, then every 500; holdout CE per W type and per count split; best = min of their sum.
python -m b1.b20_w F | C24 | C12 | C24s     -> b1/out/b20/m/COL@STEP.pt, COL.pt, COL.json"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import b1.b13_train as T
import b1.b20_lib as L
from b1.b3core import NB
from b1.b6core import m_t
from b1.core import SPL
from b1.prep import OUT

dev = 'cuda'
SM = bool(os.environ.get('B20_SMOKE'))
MD = f'{OUT}/b20/m' + ('/smk' if SM else '')
MAX1, MAX2 = (8, 16) if SM else (6000, 12000)
NCE, NCS = (64, 64) if SM else (256, 512)
LRW, LRC = T.LR['low'] / 3, 1e-3


def sched(s):
    if SM:
        return s % 4 == 0
    return (s <= 2000 and s % 250 == 0) or (s > 2000 and s % 500 == 0)


def cs_data(D, s, col):
    """count-split pairs of LowData D for level s -> features, target, mask, n_fallback."""
    K = T.kref()
    typ = f'W{s}'
    kp = SPL[s][1]
    b, i, c, f = D.idx[typ]
    mu, ls, p, _, _ = m_t(K['m'], D.ts, kp, b, i, K['sst'])
    fe = torch.tensor(K['d']['bins6'][typ].fe, dtype=torch.float64, device=dev)
    fs = torch.where(f >= 0, f, torch.full_like(f, NB // 2))
    z = (fe[c, fs] + fe[c, fs + 1]) / 2
    sh = torch.where(p > 0, torch.sigmoid(mu.double() + ls.double().exp() * z), torch.full_like(z, .5))
    a, bq = (2 * p.double() * sh).float(), (2 * p.double() * (1 - sh)).float()
    X = L.cs_feat(D.ts, s, b, i, a, bq)
    cp = L.cnt_c3(D.ts, kp, b, i)
    y = L.cnt_c3(D.ts, kp // 2, b, 2 * i).long()
    M = L.cs_mask(s, cp, a, bq, L.masked(col))
    bad = ~M.gather(1, y[:, None]).squeeze(1)
    M[bad] = L.cs_mask(s, cp[bad], a[bad], bq[bad], False)
    return X, y, M, int(bad.sum())


def cs_loss(net, X, y, M):
    lg = net(X).masked_fill(~M, -1e9)
    return F.cross_entropy(lg, y), (lg.argmax(1) == y).float().mean()


def main(col):
    os.makedirs(MD, exist_ok=True)
    if os.path.exists(f'{MD}/{col}.json'):
        print(col, 'done', flush=True)
        return
    t0 = time.time()
    torch.manual_seed(0)
    L.RULE['col'] = col
    L.patch_build()
    wt, lv = L.trains(col)
    K0 = L.k_nets()
    nets = {t: L.cnt_from(*K0[t]) for t in wt}
    css = {s: L.CSNet(SPL[s][1] // 6 + 1).to(dev) for s in lv}
    Tr, Ho = T.LowData(['Kasso'], [0], 'tr'), T.LowData(['Kasso'], [0], 'ho')
    CD = {s: (cs_data(Tr, s, col), cs_data(Ho, s, col)) for s in lv}
    print(col, 'count-split pairs', {s: (len(v[0][1]), len(v[1][1]), 'fallback', v[0][3], v[1][3]) for s, v in CD.items()},
          f'{time.time() - t0:.0f}s', flush=True)
    pw = [p for n in nets.values() for p in n.parameters() if p.requires_grad and p is not n.nb.weight]
    for n in nets.values():
        n.nb.weight.requires_grad_(False)
    pw = [p for n in nets.values() for p in n.parameters() if p.requires_grad]
    pc = [p for n in css.values() for p in n.parameters()]
    opt = torch.optim.AdamW(pw, lr=LRW, weight_decay=.01)
    optc = torch.optim.AdamW(pc, lr=LRC, weight_decay=.01) if pc else None
    gen = torch.Generator(device=dev).manual_seed(1)

    def ev():
        o = {}
        for t, n in nets.items():
            n.eval()
            o[f'ce_{t}'] = float(T.low_full(n, Ho, t))
        with torch.no_grad():
            for s, cn in css.items():
                cn.eval()
                X, y, M, _ = CD[s][1]
                lo, ac = cs_loss(cn, X, y, M)
                o[f'cs{s}'], o[f'acc{s}'] = float(lo), float(ac)
                cn.train()
        o['total'] = sum(v for k, v in o.items() if k.startswith(('ce_', 'cs')))
        return o

    def pack():
        d = {t: {k: v.detach().cpu().clone() for k, v in (nets[t].state_dict() if t in nets else K0[t][0]).items()} for t in ('W3', 'W4', 'W5')}
        d.update({f'cs{s}': {k: v.detach().cpu().clone() for k, v in css[s].state_dict().items()} for s in css})
        d.update(nsite=K0['W3'][1], site0=int(K0['W3'][2]), col=col, trained=list(wt), levels=list(lv))
        return d
    st_f = f'{MD}/{col}_state.pt'
    it, mx = 0, MAX1
    if os.path.exists(st_f):
        S = torch.load(st_f, map_location=dev, weights_only=False)
        for t in nets:
            nets[t].load_state_dict(S['nets'][t])
        for s in css:
            css[s].load_state_dict(S['css'][s])
        opt.load_state_dict(S['opt'])
        if optc:
            optc.load_state_dict(S['optc'])
        gen.set_state(S['gen'])
        log, it, mx = S['log'], S['it'], S['mx']
        print(col, 'resumed at', it, flush=True)
    else:
        log = [dict(step=0, **ev())]
        print(col, log[0], f'{time.time() - t0:.0f}s', flush=True)
        torch.save(pack(), f'{MD}/{col}@0.pt')
    while it < mx:
        it += 1
        loss = 0.
        for t, n in nets.items():
            n.train()
            a, b, _ = T.low_ce(n, Tr, t, NCE, gen, True)
            loss = loss + (a + b) / len(nets)
        lcs = 0.
        for s, cn in css.items():
            X, y, M, _ = CD[s][0]
            k = torch.randint(0, len(y), (NCS,), device=dev, generator=gen)
            lcs = lcs + cs_loss(cn, X[k], y[k], M[k])[0]
        opt.zero_grad(set_to_none=True)
        if optc:
            optc.zero_grad(set_to_none=True)
        (loss + lcs).backward()
        torch.nn.utils.clip_grad_norm_(pw, 1.)
        opt.step()
        if optc:
            optc.step()
        if it % 100 == 0:
            print(col, it, f'{time.time() - t0:.0f}s CE {float(loss):.4f} cs {float(lcs):.4f}', flush=True)
        if sched(it):
            log.append(dict(step=it, sec=time.time() - t0, **ev()))
            print(col, log[-1], flush=True)
            torch.save(pack(), f'{MD}/{col}@{it}.pt')
            if it == mx == MAX1:
                h = [r['total'] for r in log]
                if h[-1] == min(h) and h[-1] < (1 - .005) * log[-3]['total']:
                    mx = MAX2
                    print(col, 'holdout still dropping -> continue to', MAX2, flush=True)
            torch.save(dict(nets={t: n.state_dict() for t, n in nets.items()}, css={s: n.state_dict() for s, n in css.items()}, opt=opt.state_dict(),
                            optc=optc.state_dict() if optc else None, gen=gen.get_state(), log=log, it=it, mx=mx), st_f)
    best = min(log, key=lambda r: r['total'])
    torch.save(torch.load(f'{MD}/{col}@{best["step"]}.pt', weights_only=False), f'{MD}/{col}.pt')
    json.dump(dict(col=col, lrw=LRW, lrc=LRC, best=best, start=log[0], continued=mx == MAX2, fallback={s: (v[0][3], v[1][3]) for s, v in CD.items()},
                   log=log, sec=time.time() - t0), open(f'{MD}/{col}.json', 'w'), indent=1)
    if os.path.exists(st_f):
        os.remove(st_f)
    print(col, 'best', best, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    for c_ in sys.argv[1].split(','):
        main(c_)
