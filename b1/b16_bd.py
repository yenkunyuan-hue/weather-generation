"""B16 boundary loss: two-sided quantile alignment of 1-step changes by position class (generated vs the real batch)."""
import torch

from b1.core import CALM        # noqa: F401


def cls_t(h):
    """hours h (tensor) -> 0 inside a 3-h block, 1 = 3 h, 2 = 6 h, 3 = noon, 4 = midnight edge."""
    z = torch.zeros_like(h)
    z = torch.where(h % 3 == 0, z + 1, z)
    z = torch.where(h % 6 == 0, torch.full_like(z, 2), z)
    z = torch.where(h % 12 == 0, torch.full_like(z, 3), z)
    return torch.where(h % 24 == 0, torch.full_like(z, 4), z)


def qmatch(a, b):
    """L1 between the sorted values of a (gradient) and the quantiles of b at the same levels."""
    a, b = a.sort().values, b.sort().values
    if len(b) != len(a):
        p = (torch.arange(len(a), device=a.device, dtype=torch.float64) + .5) / len(a) * len(b) - .5
        p = p.clamp(0, len(b) - 1)
        i = p.floor().long().clamp(max=len(b) - 2)
        w = (p - i).to(b.dtype)
        b = b[i] * (1 - w) + b[i + 1] * w
    return (a - b).abs().mean()


def l_bd(g, kg, r, kr, classes):
    """g, r: changes (flat), kg, kr their classes. -> sum over classes of qmatch(delta) + qmatch(delta^2), per-class std ratio."""
    L, o = 0., {}
    for c in classes:
        a, b = g[kg == c], r[kr == c]
        L = L + qmatch(a, b) + qmatch(a ** 2, b ** 2)
        o[c] = float(a.detach().std() / b.std())
    return L, o


def gnorm(loss, ps, retain=False):
    g = torch.autograd.grad(loss, ps, retain_graph=retain, allow_unused=True)
    g = [torch.zeros_like(p) if x is None else x for x, p in zip(g, ps)]
    return g, torch.sqrt(sum((x ** 2).sum() for x in g))


class Lam:
    """lambda = rho |grad main| / |grad aux|, both norms as EMA, detached."""

    def __init__(self, rho, b=.98):
        self.rho, self.b, self.m, self.a = float(rho), b, None, None

    def __call__(self, gm, ga):
        gm, ga = float(gm), float(ga)
        self.m = gm if self.m is None else self.b * self.m + (1 - self.b) * gm
        self.a = ga if self.a is None else self.b * self.a + (1 - self.b) * ga
        return self.value()

    def value(self):
        return self.rho * self.m / max(self.a, 1e-12)


def step(opt, ps, gm, ga, lam, clip=1.):
    for p, x, y in zip(ps, gm, ga):
        p.grad = x + lam * y
    torch.nn.utils.clip_grad_norm_(ps, clip)
    opt.step()
