"""B21 section 2.4, the A_r line (smoke test, 1000 steps, no continuation).
f = I(m3, 3, cubic) (b19_dr.interp_means, the whole contiguous series); relative parts as in B19's DR: d = v / V3 - 1 (0 where V3 = 0),
g = f / max(V3, 0.1) - 1, r = d - g. Same statistic as A6 (RMS over each 6-h block, b2core.a6_of): A_r = RMS6(r), A_I = RMS6(g).
  S0     existing DF3 + real 3-h means; the A6 it gets = a6_of(f + 1.12 (v - f), V3) (real v)
  AR-A   amplitude model: the K chain's A6 net (b13 K low _A6), target A_r (bins refitted on the training A_r with the same Bins2
         quantile rule; the previous-block inputs use log(A_r) normalised by its own training mean / std, the same rule as a6_stats);
         new input A_I (log, normalised the same way) by a zero-init Linear on the query token. Output head kept (quantile bins, see report).
  AR-D   DF3-r: B19's DR-c (draws r = d - g given the f channel); its A6 channel replaced by A_r (same channel formula, A_r's mean / std).
  Both: lr = their training lr / 3, 1000 steps, checkpoints at 500 and 1000, holdout loss at 0 / 500 / 1000.
  O-3h rows (b13_gen.run('O3', ...) as the e36 table): real A_r + DF3-r, generated A_r + DF3-r (A_I from f of the real 3-h means).
  full   C24s skeleton (b21_lib 'C24s'), R-tail as is, AR-A + AR-D at step 1000 (A_I and f from the known 3-h prefix).
python -m b1.b21_ar chain        (s0, train, o3 @500, smoke, o3 @1000, smoke, full)  -> b1/out/b21/ar/, b1/out/b21/gen/"""
import json
import os
import sys
import time

os.environ.setdefault('B16_BD', 'b1/out/b21')

import numpy as np                 # noqa: E402
import torch                       # noqa: E402

import b1.b13_train as T           # noqa: E402
import b1.b19_dr as DR             # noqa: E402
import b1.b20_lib as L             # noqa: E402
from b1.b2core import A6_EPS, Bins2, a6_of   # noqa: E402
from b1.prep import OUT            # noqa: E402

dev = 'cuda'
SM = bool(os.environ.get('B21_SMOKE'))
AD = f'{OUT}/b21/ar' + ('/smk' if SM else '')
GD = f'{OUT}/b21/gen' + ('/smk' if SM else '')
STEPS = (4, 8) if SM else (500, 1000)
CUR = {'ai': None}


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


def build_hook():
    import b1.b9_gen as B9
    import b1.b9_low as BL
    L.RULE['col'] = None
    L.patch_build()
    b20 = BL.build9

    def build_ar(ts, typ, b, i, m, st, drop=None, a6=(0., 1.)):
        out = b20(ts, typ, b, i, m, st, drop, a6)
        if typ == 'A6' and hasattr(ts, 'AI'):
            ii = torch.as_tensor(i, device=b.device)
            ii = ii.expand(len(b)) if ii.dim() == 0 else ii
            L.CV['v'] = ts.AI[b, ii.clamp(max=ts.AI.shape[1] - 1)]
        return out
    BL.build9 = build_ar
    B9.build9 = build_ar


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
    build_hook()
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


# ------------------------------------------------------------------ generation hooks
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


def install_amp(G, step, prefix=None):
    """G draws A_r with AR-A: nets / decode table / previous-value normalisation swapped; A_I given through b20_lib.CV.
    prefix(i) -> number of known 3-h blocks to build f on (None: the whole series)."""
    net, mid, ARN, AIN = amp_net(step)
    G.nets = dict(G.nets, A6=net)
    G.mid = dict(G.mid, A6=mid)
    G.a6s = ARN
    oh, ol = G.head, G.low_draw

    def head(typ, toks, rows):
        if typ != 'A6':
            return oh(typ, toks, rows)
        L.CV['v'] = CUR['ai']
        try:
            return oh(typ, toks, rows)
        finally:
            L.CV['v'] = None

    def low_draw(typ, i, ncls=None):
        if typ == 'A6':
            n3 = G.ts.hk[3].shape[1]
            k = min(2 * i + 50, n3) if prefix is None else min(prefix(i), n3)
            CUR['ai'] = ai_feat(G.ts.hk[3][:, :k, 0], i, AIN)
        return ol(typ, i, ncls)
    G.head, G.low_draw = head, low_draw
    return ARN


def hourly_dr(step, ARN):
    import b1.b13_gen as G13

    @torch.no_grad()
    def hourly(G, M):
        from b1.b2_df import cond2
        net, ck = DR.load_dr(f'{AD}/AR-D@{step}.pt')
        sd = ck['sd']
        ts, rp = G.ts, G.rep
        H = int(ts.nh.max())
        cs = torch.tensor(np.stack([q['cs'][:H] for q in rp]), dtype=torch.float32, device=dev)
        X3 = ts.hk[3][:, :H // 3, 0].double().cpu().numpy()
        f = np.zeros((len(rp), H))
        for r, q in enumerate(rp):
            n3 = int(ts.nh[r]) // 3
            f[r, :n3 * 3] = DR.interp_means(X3[r, :n3], 3, 'cubic')
            f[r, n3 * 3:] = 5.
        G.fneg = int((f < 0).sum())
        G.fmin = float(f.min())
        f = torch.tensor(f, dtype=torch.float32, device=dev)
        V3r = ts.hk[3][:, :H // 3, 0].repeat_interleave(3, 1)
        g = DR.gline(f, V3r)
        cond = torch.cat([cond2(ts, ARN, cs), DR.fchan(f)[:, None]], 1)
        gen = torch.Generator(device=dev).manual_seed(13 + 1000 * M.seed)
        vs, gs = [], []
        for a in range(0, len(rp), 8):
            z = slice(a, a + 8)
            x = torch.randn(cond[z].shape[0], 2, H, generator=gen, device=dev)
            d, dk, _ = DR.sample_dr(net, cond[z], cs[z], sd, g[z], x, G13.DFSTEPS)
            X = ts.hk[3][z, :H // 3]
            k3 = torch.where(X[..., 2] > 0, X[..., 1] / X[..., 2].clamp_min(1e-6), torch.zeros_like(X[..., 1])).repeat_interleave(3, 1)
            vs.append((V3r[z] * (1 + d)).cpu().numpy()), gs.append((k3 * (1 + dk) * cs[z]).cpu().numpy())
        return np.concatenate(vs), np.concatenate(gs)
    return hourly


def o3(tag, grps):
    """tag: S0 | real@STEP | gen@STEP  -> b1/out/b21/gen/O3_{tag}/O3_K_K_s0_{g}.npz"""
    import b1.b13_gen as G13
    mode, _, st = tag.partition('@')
    G13.GDIR = f'{GD}/O3_{tag.replace("@", "_")}'
    mk, hr = G13.make_gen, G13.hourly
    ARN = torch.load(f'{AD}/AR-A@{st}.pt', weights_only=False)['ARN'] if st else None

    def make_gen(*a, **k):
        G = mk(*a, **k)
        if mode in ('S0', 'real'):
            def a6():
                for r, q in enumerate(G.rep):
                    f, d, g, rr, ar, ai = parts_np(q['v'], q['h'][3]['V'])
                    if mode == 'S0':
                        A = a6_of(f + 1.12 * (np.asarray(q['v'], float)[:len(f)] - f), np.asarray(q['h'][3]['V'], float))
                    else:
                        A = ar
                    n = min(len(A), G.ts.A6.shape[1])
                    G.ts.A6[r] = 0.
                    G.ts.A6[r, :n] = torch.tensor(A[:n], dtype=G.ts.A6.dtype, device=dev)
            G.a6 = a6
        else:
            install_amp(G, st)
        return G
    G13.make_gen = make_gen
    if mode != 'S0':
        G13.hourly = hourly_dr(st, ARN)
    try:
        for g in grps:
            G13.run('O3', 'K_K_s0', g)
    finally:
        G13.make_gen, G13.hourly = mk, hr


# ------------------------------------------------------------------ smoke table
def smoke():
    from b1.b19_read import GR
    from b1.b15_check import years
    from b1.core import CALM
    _, Q = years()
    sets = {'真实 A6 + 现有 DF3': f'{OUT}/b20/gen/O3_real_K/O3_K_K_s0_{{g}}.npz', '生成 A6 + 现有 DF3': f'{OUT}/b13/gen/O3_K_K_s0_{{g}}.npz',
            'S0': f'{GD}/O3_S0/O3_K_K_s0_{{g}}.npz'}
    for st in STEPS:
        sets[f'真实 A_r + DF3-r @{st}'] = f'{GD}/O3_real_{st}/O3_K_K_s0_{{g}}.npz'
        sets[f'生成 A_r + DF3-r @{st}'] = f'{GD}/O3_gen_{st}/O3_K_K_s0_{{g}}.npz'
    band = lambda n: (lambda fr: (fr > 1 / 6) & (fr <= 1 / 3))(np.fft.rfftfreq(n, 1.))

    def dec(v, m3):
        n = len(m3) * 3
        v = v[:n]
        k = band(n)
        Fq = lambda x: np.fft.rfft(x - x.mean())[k]
        rep = np.repeat(m3, 3)
        f = DR.interp_means(m3, 3, 'cubic')
        Fv, Fr, Fd, Ff, Fe = Fq(v), Fq(rep), Fq(v - rep), Fq(f), Fq(v - f)
        e = lambda a: float((np.abs(a) ** 2).sum())
        x = lambda a, b: float(2 * np.real(a * np.conj(b)).sum())
        P = np.abs(np.fft.rfft(v - v.mean())) ** 2
        fr = np.fft.rfftfreq(n, 1.)
        return dict(E=e(Fv), Er=e(Fr), Ed=e(Fd), Ex=x(Fr, Fd), Ef=e(Ff), Ee=e(Fe), Efx=x(Ff, Fe), E3=float(P[fr > 1 / 3].sum()), s1=float(np.diff(v).std()))

    def lulls(v):
        z = np.concatenate([[0], (v < CALM).astype(int), [0]])
        dz = np.diff(z)
        s0, e0 = np.where(dz == 1)[0], np.where(dz == -1)[0]
        Ln = (e0 - s0)[(s0 > 0) & (e0 < len(v))]
        return (Ln <= 2).sum(), (Ln <= 3).sum()

    real = {}
    for y, q in Q.items():
        if SM and y not in GR['hold']:
            continue
        nd = q['ndays']
        v = np.asarray(q['v'][:nd * 24], float)
        m3 = v.reshape(-1, 3).mean(1)
        real[y] = dec(v, m3)
        real[y]['l12'], real[y]['l3'] = lulls(v)
        _, _, _, _, ar, _ = parts_np(v, m3)
        real[y]['ar'], real[y]['a6'], real[y]['dist'] = ar, a6_of(v, m3), np.abs(m3 - CALM)
    out = {}
    for nm, pat in sets.items():
        acc, amp = [], {0: [], 1: [], 2: []}
        vmin, fneg = [], []
        ok = True
        for g in (['hold'] if SM else GR):
            p = pat.format(g=g)
            if not os.path.exists(p):
                ok = False
                break
            Z = np.load(p)
            ys = [int(y) for y in Z['years']]
            ns = len(Z['v']) // len(ys)
            for i, y in enumerate(ys):
                nd = Q[y]['ndays']
                R0 = real[y]
                for j in range(ns):
                    r = i * ns + j
                    v = Z['v'][r, :nd * 24].astype(float)
                    m3 = Z['V3'][r, :nd * 8].astype(float)
                    o = dec(v, m3)
                    l12, l3 = lulls(v)
                    yf = nd / 365.
                    row = {k: o[k] / R0['E'] for k in ('E', 'Er', 'Ed', 'Ex', 'Ef', 'Ee', 'Efx')}
                    row.update(E3=o['E3'] / R0['E3'], s1=o['s1'] / R0['s1'] - 1, l12=l12 / yf, l3=l3 / yf)
                    acc.append(row)
                    A = Z['A6'][r, :nd * 4].astype(float)
                    ref = R0['ar'] if 'A_r' in nm else R0['a6']
                    n6 = min(len(A), len(ref))
                    i6 = np.minimum(np.arange(len(R0['dist'])) // 2, n6 - 1)
                    for kb, (lo, hi) in enumerate(((0, .3), (.3, 1), (1, 99))):
                        w = np.unique(i6[(R0['dist'] >= lo) & (R0['dist'] < hi)])
                        if len(w):
                            amp[kb].append(np.sqrt((A[w] ** 2).mean() / max((ref[w] ** 2).mean(), 1e-12)))
                    vmin.append(v.min())
                    f = DR.interp_means(m3, 3, 'cubic')
                    fneg.append(float((f < 0).mean()))
        if not ok:
            continue
        o = {k: float(np.mean([a[k] for a in acc])) for k in acc[0]}
        for kb in amp:
            a = np.asarray(amp[kb])
            o[f'amp{kb}'] = float(np.nanmean(a)) if len(a) else np.nan
        o['vmin'], o['fneg'] = float(np.min(vmin)), float(np.mean(fneg))
        out[nm] = o
    rr = {k: float(np.mean([real[y][k] / real[y]['E'] for y in real])) for k in ('E', 'Er', 'Ed', 'Ex', 'Ef', 'Ee', 'Efx')}
    rr.update(E3=1., s1=0., l12=float(np.mean([real[y]['l12'] / (Q[y]['ndays'] / 365.) for y in real])),
              l3=float(np.mean([real[y]['l3'] / (Q[y]['ndays'] / 365.) for y in real])), amp0=1., amp1=1., amp2=1.)
    out = {'real': rr, **out}
    la = json.load(open(f'{AD}/AR-A.json')) if os.path.exists(f'{AD}/AR-A.json') else {}
    ld = json.load(open(f'{AD}/AR-D.json')) if os.path.exists(f'{AD}/AR-D.json') else {}
    json.dump(dict(rows=out, amp=la, df=ld), open(f'{AD}/smoke.json', 'w'), indent=1)
    K = [('E', '3–6 h 能量'), ('Er', '阶梯'), ('Ed', '偏差'), ('Ex', '交叉（阶梯×偏差）'), ('Ef', '连线'), ('Ee', '残差'), ('Efx', '交叉（连线×残差）'),
         ('E3', '< 3 h 能量'), ('l12', 'hourly lull 1–2 h /年'), ('l3', 'hourly lull ≤3 h /年'), ('s1', '1 h 变化 std 对真实'),
         ('amp0', '幅度 生成/真实 距离<0.3'), ('amp1', '幅度 生成/真实 0.3–1'), ('amp2', '幅度 生成/真实 >1'), ('vmin', 'v 最小'), ('fneg', 'f<0 的比例')]
    cs = list(out)
    Lm = ['# B21 2.4 A_r smoke 表（O-3h：真实 3-h 均值，21 个源年；能量各项为对真实 E36(v) 的比值，逐样本对自己源年再平均）', '',
          '| 指标 | ' + ' | '.join(cs) + ' |', '|' + '---|' * (len(cs) + 1)]
    for k, nm in K:
        Lm.append(f'| {nm} | ' + ' | '.join('–' if out[c].get(k) is None else (f'{out[c][k]:+.1%}' if k == 's1' else f'{out[c][k]:.3f}') for c in cs) + ' |')
    Lm += ['', '幅度：A6 行比的是 A6，A_r 行比的是 A_r（各自对真实同一统计量）。', '',
           f'AR-A holdout CE：{[(r["step"], round(r["ce"], 4)) for r in la.get("log", [])]}；AR-D holdout L2：{[(r["step"], round(r["main"], 5)) for r in ld.get("log", [])]}']
    open(f'{AD}/smoke.md', 'w').write('\n'.join(Lm) + '\n')
    print('\n'.join(Lm), flush=True)


# ------------------------------------------------------------------ full chain on C24s
def full(step, grps):
    import b1.b16_lib as L16
    name = f'B21-C24s-AR{step}'
    if name not in L16.LOWER:
        L16.LOWER.append(name)
    import b1.b19_gen as B19G
    import b1.b2_df as B2
    import b1.b15r_gen as R
    import b1.b16_gen as G16
    import b1.b20_gen as BG
    import b1.b21_lib as L21
    ck = L21.install('C24s')
    BG.patch_mods(R.G13, ck)
    sc = R.set_c3

    def set_c3(ts, c3=None):
        out = sc(ts, c3)
        A = sys._getframe(1).f_locals.get('A')
        if isinstance(A, dict) and 'cs12' in A:
            ts.b20cs = {12: A['cs12'], 6: A['cs6']}
        return out
    R.set_c3 = set_c3
    ARN = torch.load(f'{AD}/AR-A@{step}.pt', weights_only=False)['ARN']
    mk = R.G13.make_gen

    def make_gen(*a, **k):
        G = mk(*a, **k)
        install_amp(G, step, prefix=lambda i: 2 * i + 2 + 8)
        return G
    R.G13.make_gen = make_gen

    class ReAR(B19G.Re19):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.dr, ckd = DR.load_dr(f'{AD}/AR-D@{step}.pt')
            self.dr_sd, self.dr_kind = ckd['sd'], 'cubic'
            N, H = self.N, R.H
            for key, n, lv in (('cs12', 12, 'W3'), ('cs6', 6, 'W4')):
                self.A[key] = torch.zeros(N, H // n, device='cuda')
                self.A0[key] = self.A[key].clone()
                self.U[key], self.LV[key] = n, lv

        def df2(self, *a, **k):
            c0 = B2.cond2
            B2.cond2 = lambda sl, a6, cs: c0(sl, ARN, cs)
            try:
                return super().df2(*a, **k)
            finally:
                B2.cond2 = c0
    G16.Re16 = ReAR
    G16.main(name, grps)
    print('full', name, grps, 'count-split fallbacks', BG.STAT['csdead'], flush=True)


def chain():
    os.makedirs(AD, exist_ok=True)
    gr = ['hold'] if SM else ['hold', 'eval', 'train']
    import subprocess
    sub = lambda *a: subprocess.run([sys.executable, '-m', 'b1.b21_ar', *a], check=False).returncode
    print('S0', sub('o3', 'S0', ','.join(gr)), flush=True)
    a = train_amp()
    train_df(tuple(a['ARN']))
    for st in STEPS:
        for m in ('real', 'gen'):
            print(m, st, sub('o3', f'{m}@{st}', ','.join(gr)), flush=True)
        smoke()
    print('full', sub('full', str(STEPS[1]), ','.join(gr)), flush=True)


if __name__ == '__main__':
    md = sys.argv[1]
    if md == 'chain':
        chain()
    elif md == 'o3':
        o3(sys.argv[2], sys.argv[3].split(','))
    elif md == 'smoke':
        smoke()
    elif md == 'full':
        full(int(sys.argv[2]), sys.argv[3].split(','))
    elif md == 'train':
        a = train_amp()
        train_df(tuple(a['ARN']))
