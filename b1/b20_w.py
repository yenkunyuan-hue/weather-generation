"""Training of column F: W3 / W4 / W5 fine-tuned from the starting nets (b13_train) with cross-entropy only, the calm input being n_L / 8
(b20_lib). lr = the starting nets' lr / 3, up to 6000 steps; checkpoints every 250 steps to 2000, then every 500; the step with the lowest
sum of the three holdout cross-entropies is kept.
python -m b1.b20_w     -> b1/out/b20/m/F@STEP.pt, F.pt, F.json"""
import json
import os
import time

import torch

import b1.b13_train as T
import b1.b20_lib as L
from b1.prep import OUT

dev = 'cuda'
SM = bool(os.environ.get('B20_SMOKE'))
MD = f'{OUT}/b20/m' + ('/smk' if SM else '')
MAX1, MAX2 = (8, 16) if SM else (6000, 12000)
NCE = 64 if SM else 256
LRW = T.LR['low'] / 3


def sched(s):
    if SM:
        return s % 4 == 0
    return (s <= 2000 and s % 250 == 0) or (s > 2000 and s % 500 == 0)


def main(col):
    os.makedirs(MD, exist_ok=True)
    if os.path.exists(f'{MD}/{col}.json'):
        print(col, 'done', flush=True)
        return
    t0 = time.time()
    torch.manual_seed(0)
    T.BUILD['f'] = L.build_f
    wt = ('W3', 'W4', 'W5')
    K0 = L.k_nets()
    nets = {t: L.cnt_from(*K0[t]) for t in wt}
    Tr, Ho = T.LowData(['Kasso'], [0], 'tr'), T.LowData(['Kasso'], [0], 'ho')
    for n in nets.values():
        n.nb.weight.requires_grad_(False)
    pw = [p for n in nets.values() for p in n.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(pw, lr=LRW, weight_decay=.01)
    gen = torch.Generator(device=dev).manual_seed(1)

    def ev():
        o = {}
        for t, n in nets.items():
            n.eval()
            o[f'ce_{t}'] = float(T.low_full(n, Ho, t))
        o['total'] = sum(o.values())
        return o

    def pack():
        d = {t: {k: v.detach().cpu().clone() for k, v in (nets[t].state_dict() if t in nets else K0[t][0]).items()} for t in ('W3', 'W4', 'W5')}
        d.update(nsite=K0['W3'][1], site0=int(K0['W3'][2]), col=col, trained=list(wt), levels=[])
        return d
    st_f = f'{MD}/{col}_state.pt'
    it, mx = 0, MAX1
    if os.path.exists(st_f):
        S = torch.load(st_f, map_location=dev, weights_only=False)
        for t in nets:
            nets[t].load_state_dict(S['nets'][t])
        opt.load_state_dict(S['opt'])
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
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pw, 1.)
        opt.step()
        if it % 100 == 0:
            print(col, it, f'{time.time() - t0:.0f}s CE {float(loss):.4f}', flush=True)
        if sched(it):
            log.append(dict(step=it, sec=time.time() - t0, **ev()))
            print(col, log[-1], flush=True)
            torch.save(pack(), f'{MD}/{col}@{it}.pt')
            if it == mx == MAX1:
                h = [r['total'] for r in log]
                if h[-1] == min(h) and h[-1] < (1 - .005) * log[-3]['total']:
                    mx = MAX2
                    print(col, 'holdout still dropping -> continue to', MAX2, flush=True)
            torch.save(dict(nets={t: n.state_dict() for t, n in nets.items()}, opt=opt.state_dict(), gen=gen.get_state(), log=log, it=it, mx=mx), st_f)
    best = min(log, key=lambda r: r['total'])
    torch.save(torch.load(f'{MD}/{col}@{best["step"]}.pt', weights_only=False), f'{MD}/{col}.pt')
    json.dump(dict(col=col, lrw=LRW, best=best, start=log[0], continued=mx == MAX2, log=log, sec=time.time() - t0), open(f'{MD}/{col}.json', 'w'), indent=1)
    if os.path.exists(st_f):
        os.remove(st_f)
    print(col, 'best', best, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main('F')
