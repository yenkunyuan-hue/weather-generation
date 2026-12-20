"""B16 shared pieces: the exactness step of the hourly diffusion at 3 h / 6 h / 12 h / 1 d, flat or smooth, and column definitions.

Current step (b1.df.project): DF3 predicts d = v / V3 - 1 (zero mean inside every 3-h block by definition of the training target);
at every denoising step the block mean of d is subtracted (a constant per 3-h block), then deviations are shrunk where v < 0.
Lock at L hours, flat: v <- v + (mean_L(V3) - mean_L(v)), one constant per L block (L = 3: the current step, same numbers).
Smooth (-P): v <- v + delta(t), hourly delta with the needed block means and the smallest sum of squared second differences; hours that
are already accepted (re-runs) have delta = 0 and count in the differences, so there is no step against them either.
v >= 0: as in the current step, deviations from the block mean are shrunk in blocks with negative values (here: L blocks).
Solar (dk) keeps the current 3-h step in every column.
"""
import os

import torch

from b1.df import abar, project
from b1.prep import OUT

BD = os.environ.get('B16_BD') or f'{OUT}/b16' + ('/smk' if os.environ.get('B16_SMOKE') else '')       # B17 sets B16_BD = b1/out/b17
MD, GD, KD = f'{BD}/m', f'{BD}/gen', f'{BD}/skel'
RHO = ('0.3', '1', '3')
LOCK = {'S1': (3, 0), 'P': (3, 1), 'S3': (6, 0), 'S12': (12, 0), 'S2': (24, 0), 'S3-P': (6, 1), 'S12-P': (12, 1), 'S2-P': (24, 1), 'S1-none': (0, 0)}
LOWER = ['S1', 'P', 'S3', 'S3-P', 'S12', 'S12-P', 'S2', 'S2-P', 'S4'] + [f'D-{r}' for r in RHO] + [f'W-{r}' for r in RHO]
UPPER = [f'Ca-{r}' for r in RHO] + ['Cc', 'Cac']
B17W = ['X1', 'X2-0.3', 'X2-1', 'X3-0.3', 'X3-1']                     # B17: W3 / W4 / W5 fine-tuned on switch pairs
B17D = {'XD-2': 'X2-1', 'XD-3': 'X3-1'}                                # B17: DF3 fine-tuned (D-rho) on the skeleton of that W column
LOWER += B17W + list(B17D)
B18W = ['V-W-0.3', 'V-W-1', 'V-G']                                      # B18: W3 / W4 / W5 / A6 fine-tuned with L_day (run with B16_BD=b1/out/b18)
B18D = {'V-D': '', 'V-WD': 'V-W-1'}                                     # B18: DF3 fine-tuned with L_amp (on that W column's skeleton)
LOWER += B18W + list(B18D)


def w_of(col):
    """the W3-W5 column a lower column uses ('' = the K checkpoint)."""
    b = col.split('@')[0]
    if b in B17D:
        return B17D[b]
    if b in B18D:
        return B18D[b]
    return col if b.startswith('W-') or b in B17W or b in B18W else ''
VMIN = .1
_M = {}


def spline(H, L, pin, dev):
    """(H, H / L) matrix: needed block means -> delta."""
    k = (H, L, bool(pin))
    if k not in _M:
        nb, p = H // L, 2 if pin else 0
        n = H + p
        e = torch.eye(n, dtype=torch.float64, device=dev)
        D = (e[:-2] - 2 * e[1:-1] + e[2:])[:, p:]                        # second differences, the two pinned hours are zero
        A = torch.zeros(nb, H, dtype=torch.float64, device=dev)
        A[torch.arange(H, device=dev) // L, torch.arange(H, device=dev)] = 1 / L
        K = torch.zeros(H + nb, H + nb, dtype=torch.float64, device=dev)
        K[:H, :H], K[:H, H:], K[H:, :H] = D.T @ D, A.T, A
        R = torch.zeros(H + nb, nb, dtype=torch.float64, device=dev)
        R[H:] = torch.eye(nb, dtype=torch.float64, device=dev)
        X = torch.linalg.solve(K, R)[:H]
        assert float((A @ X - torch.eye(nb, dtype=torch.float64, device=dev)).abs().max()) < 1e-6
        _M[k] = X.float()
        del e, D, A, K, R
    return _M[k]


def lock_v(v, V3r, L, smooth, n0=0):
    """v, V3r (B, H): hourly wind and the 3-h skeleton repeated to hours -> v with exact L-hour means (hours >= n0; n0 = multiple of L)."""
    B, H = v.shape
    u, T = v[:, n0:], V3r[:, n0:].reshape(B, -1, L).mean(-1)
    need = T - u.reshape(B, -1, L).mean(-1)
    u = u + (need @ spline(H - n0, L, n0 > 0, v.device).T if smooth else need.repeat_interleave(L, 1))
    w = u.reshape(B, -1, L)
    m = w.amin(-1, keepdim=True)
    t = T[..., None]
    w = torch.where(m < 0, t + (w - t) * (t / (t - m).clamp_min(1e-6)), w)
    return torch.cat([v[:, :n0], w.reshape(B, H - n0)], 1)


def exact(d, dk, cs, V3r, L, smooth, n0):
    """-> d, dk, v after the column's exactness step. L = 0: no step for the wind."""
    d3, dk = project(d, dk, cs)
    if L == 3 and not smooth:
        return d3, dk, V3r * (1 + d3)
    v = V3r * (1 + d)
    v = v.clamp_min(0) if L == 0 else lock_v(v, V3r, L, smooth, n0)
    return (v / V3r.clamp_min(VMIN) - 1).clamp(-1, 20), dk, v


@torch.no_grad()
def sample_lock(net, cond, cs, V3r, sd, x, steps, L=3, smooth=0, x0k=None, n0=0):
    """b15s_gen.sample_x with the column's exactness step. -> d, dk, v (B, H). n0: first hour that is drawn (x0k hours before it are held)."""
    B, dev = cond.shape[0], cond.device
    ts = torch.linspace(1, 0, steps + 1, device=dev)
    day = (cs > 0).float()
    for n in range(steps):
        t, tn = ts[n], ts[n + 1]
        ab, abn = abar(t.clamp(min=1e-3)), (abar(tn) if tn > 0 else torch.tensor(1.0, device=dev))
        o = net(x, t.expand(B), cond)
        x0 = ab.sqrt() * x - (1 - ab).sqrt() * o
        d, dk, v = exact(x0[:, 0] * sd[0], x0[:, 1] * sd[1] * day, cs, V3r, L, smooth, n0)
        x0 = torch.stack([d / sd[0], dk / sd[1]], 1)
        if x0k is not None:
            x0[..., :x0k.shape[-1]] = x0k
        if tn <= 0:
            break
        eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
        x = abn.sqrt() * x0 + (1 - abn).clamp_min(0).sqrt() * eps
    return x0[:, 0] * sd[0], x0[:, 1] * sd[1] * day, v


def load_df(col, dev):
    """DF3 of a column (None: the K checkpoint stays)."""
    if not (col.startswith('D-') or col.split('@')[0] in B17D or col.split('@')[0] in B18D):
        return None
    import b1.b13_train as T
    return T.load_net('df', f'{MD}/{col}.pt', T.COLS['K']['size'])[0].eval()


def patch_mods(G13, col):
    """W-rho columns: W3 / W4 / W5 of the K lower chain replaced by the fine-tuned ones (A6 and solar K stay)."""
    col = w_of(col)
    if not col:
        return
    from b1.b16_w import load_w
    cls = G13.Mods

    def f(set_):
        M = cls(set_)
        if col.split('@')[0] in B18W:                                       # B18: also A6
            from b1.b16_w import nb_from
            ck = torch.load(f'{MD}/{col}.pt', map_location='cuda', weights_only=False)
            mk = nb_from
            if 'gs.weight' in ck['W3']:                                     # V-G: new S_b input (installs its hooks on import)
                from b1.b18_g import g_from as mk
            M.lnets.update({t: mk(ck[t], ck['nsite'], ck['site0']).eval() for t in ('W3', 'W4', 'W5', 'A6') if t in ck})
        else:
            M.lnets.update(load_w(col))
        return M
    G13.Mods = f
