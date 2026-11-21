"""Weight measures of broadcast (the paper's §4.3): MLP gain, in-context MLP gain, and per-head OV
gain and label preservation."""
from __future__ import annotations

import math

import torch

from .arch import Arch, HeadGroup, MLPParts


def unit(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True)


def random_unit(n: int, d: int, seed: int, device) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return unit(torch.randn(n, d, generator=g)).to(device)


def random_rotation(d: int, seed: int, device) -> torch.Tensor:
    """A fixed random orthogonal matrix (QR of a Gaussian, signs fixed so it is Haar distributed)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    Q, R = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    Q = Q * torch.sign(torch.diagonal(R))[None]
    return Q.float().to(device)


# ---- MLP gain ------------------------------------------------------------------------------------

@torch.no_grad()
def mlp_out_norms(mlp: MLPParts, V: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    """Weights-only: ||MLP(v)|| for each unit direction v (the block's own pre-norm included)."""
    return torch.cat([mlp(V[i:i + chunk]).norm(dim=-1) for i in range(0, len(V), chunk)])


def _act_and_slope(act, g: torch.Tensor):
    with torch.enable_grad():
        x = g.detach().requires_grad_(True)
        y = act(x)
        (s,) = torch.autograd.grad(y.sum(), x)
    return y.detach(), s.detach()


@torch.no_grad()
def mlp_jvp(mlp: MLPParts, X: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """Jacobian-vector products of the MLP block at residuals X [P, d] along directions V [K, d]:
    returns [P, K, d] = J_MLP(x_p) v_k."""
    P, d = X.shape
    K = V.shape[0]
    Xn = X.to(mlp.norm.weight.dtype)
    Vn = V.to(Xn.dtype)
    norm = lambda x: mlp.norm(x[None])[0]  # noqa: E731
    tangents = lambda x: torch.func.vmap(lambda v: torch.func.jvp(norm, (x,), (v,))[1])(Vn)  # noqa: E731
    dpre = torch.func.vmap(tangents)(Xn).float()                      # [P, K, d]
    pre = mlp.norm(Xn).float()                                        # [P, d]
    g = pre @ mlp.Wg.T + (mlp.bg if mlp.bg is not None else 0)
    a, s = _act_and_slope(mlp.act, g)                                 # [P, n]
    dg = dpre @ mlp.Wg.T                                              # [P, K, n]
    if mlp.kind == "swiglu":
        u = pre @ mlp.Wu.T
        dz = (s * u)[:, None] * dg + a[:, None] * (dpre @ mlp.Wu.T)
    else:
        dz = s[:, None] * dg
    return dz @ mlp.Wd.T


@torch.no_grad()
def mlp_jvp_norms(mlp: MLPParts, X: torch.Tensor, V: torch.Tensor, budget: float = 2.5e8) -> torch.Tensor:
    """||J_MLP(x_p) v_k|| as [P, K], chunked so the [p, k, n] intermediate stays near `budget` floats."""
    n = mlp.Wg.shape[0]
    out = torch.empty(X.shape[0], V.shape[0], device=X.device)
    kc = min(V.shape[0], max(1, int(budget // n)))
    pc = max(1, int(budget // (n * kc)))
    for k0 in range(0, V.shape[0], kc):
        for p0 in range(0, X.shape[0], pc):
            out[p0:p0 + pc, k0:k0 + kc] = mlp_jvp(mlp, X[p0:p0 + pc], V[k0:k0 + kc]).norm(dim=-1)
    return out


@torch.no_grad()
def mlp_jacobian(mlp: MLPParts, X: torch.Tensor, chunk: int = 4) -> torch.Tensor:
    """Explicit local Jacobians [P, d_out, d_in] of the MLP block at residuals X [P, d]."""
    d = X.shape[1]
    eye = torch.eye(d, device=X.device)
    outs = [mlp_jvp(mlp, X[i:i + chunk], eye).transpose(1, 2) for i in range(0, len(X), chunk)]
    return torch.cat(outs)


# ---- heads ---------------------------------------------------------------------------------------

@torch.no_grad()
def head_metrics(hg: HeadGroup, P: torch.Tensor, R0: torch.Tensor, chunk_heads: int = 8) -> dict:
    """For every head of the group, on population P [K, d] (unit) with the random baseline R0 [K, d]:
       gain  = mean ||W_OV v|| over P / mean ||W_OV r|| over R0
       lp    = MRR of cos(W_OV v_i, v_i) among {cos(W_OV v_i, v_j)}_j, minus the same on R0."""
    gains, lps = [], []
    for h0 in range(0, hg.n_heads, chunk_heads):
        Wv, Wo = hg.Wv[h0:h0 + chunk_heads], hg.Wo[h0:h0 + chunk_heads]

        def ov(X):
            return torch.einsum("hdk,hmk->hmd", Wo, torch.einsum("hkn,mn->hmk", Wv, X))

        def mrr(X):
            Y = unit(ov(X))                                            # [h, K, d]
            C = Y @ X.T                                                # [h, K, K] cos(W v_i, v_j)
            diag = torch.diagonal(C, dim1=1, dim2=2)                   # [h, K]
            rank = 1 + (C > diag[..., None]).sum(-1)
            return (1.0 / rank.float()).mean(-1)

        gp = ov(P).norm(dim=-1).mean(-1)
        gr = ov(R0).norm(dim=-1).mean(-1)
        gains.append(gp / gr)
        lps.append(mrr(P) - mrr(R0))
    return dict(gain=torch.cat(gains).cpu(), lp=torch.cat(lps).cpu())


def broadcast_select(gain, lp, frac: float, min_k: int) -> list[int]:
    """The paper's selection: rank heads by each metric (1 = best), score each by its worse rank,
    keep the best ceil(frac * N) (at least min_k). Ties by the sum of the two ranks."""
    gain, lp = torch.as_tensor(gain), torch.as_tensor(lp)
    N = len(gain)
    rg = torch.empty(N, dtype=torch.long); rg[torch.argsort(-gain)] = torch.arange(1, N + 1)
    rl = torch.empty(N, dtype=torch.long); rl[torch.argsort(-lp)] = torch.arange(1, N + 1)
    worse = torch.maximum(rg, rl)
    k = max(min_k, math.ceil(frac * N))
    order = sorted(range(N), key=lambda i: (int(worse[i]), int(rg[i] + rl[i])))
    return order[:k]
