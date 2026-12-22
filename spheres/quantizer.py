"""Lattice quantizers: search for lattices that round random vectors with the least error.

Quantizing a vector = replacing it with the nearest lattice point. The figure of merit is
the normalized second moment

    G = E[ |x - Q(x)|^2 ] / ( D * V^(2/D) )

for x uniform over space, V = volume per lattice point. Lower is better; G is scale
invariant. Reference values (Conway & Sloane; Agrell & Allen): Z^D 1/12 = 0.0833333,
A2 0.0801875, A3* (BCC) 0.0785433, D3 (FCC) 0.0787374, D4 0.0766030, D5* 0.0756254,
E6* 0.0742437, E7* 0.0731165, E8 0.0716821.

Note the twist versus packing: the best quantizers in 3, 5, 6, 7 D are the DUALS of the
best packings (BCC beats FCC).

Search: many random bases at once; each step samples x uniformly in the cell (fractional
u ~ U[0,1)^D), finds the nearest lattice point by checking round(u) + {-1,0,1}^D on an
LLL-reduced basis, and takes a gradient step on G (stochastic gradient descent, as in the
published lattice-quantizer searches). Bases are LLL-reduced and rescaled to unit volume
every `reduce_every` steps.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import torch

from .lattice_id import catalogue, idealize, identify, lll


def offsets(d: int, k: int, device) -> torch.Tensor:
    return torch.tensor(list(itertools.product(range(-k, k + 1), repeat=d)),
                        dtype=torch.float32, device=device)


def nearest_error(u: torch.Tensor, h: torch.Tensor, offs: torch.Tensor, budget: int = 1 << 25):
    """u (B,M,D) fractional points, h (B,D,D). Returns quantization error vectors (B,M,D),
    differentiable with respect to h (the nearest point index is chosen without grad)."""
    B, M, D = u.shape
    C = offs.shape[0]
    n0 = torch.round(u)
    step = max(1, budget // (B * C * D))
    nstar = torch.empty_like(u)
    with torch.no_grad():
        for a in range(0, M, step):
            uu, nn = u[:, a:a + step], n0[:, a:a + step]
            cand = nn[:, :, None, :] + offs                         # (B,m,C,D)
            x = torch.einsum("bmcd,bde->bmce", uu[:, :, None, :] - cand, h)
            best = (x * x).sum(-1).argmin(-1)                        # (B,m)
            nstar[:, a:a + step] = torch.gather(
                cand, 2, best[..., None, None].expand(-1, -1, 1, D)).squeeze(2)
    return torch.einsum("bmd,bde->bme", u - nstar, h)


def nsm(h: torch.Tensor, samples: int = 200_000, k: int = 1, batch: int = 4096, seed: int = 0):
    """Monte Carlo normalized second moment per basis: (mean, standard error)."""
    B, D, _ = h.shape
    offs = offsets(D, k, h.device)
    g = torch.Generator(device=h.device).manual_seed(seed)
    vol = torch.linalg.det(h).abs()
    acc, acc2, n = torch.zeros(B, device=h.device), torch.zeros(B, device=h.device), 0
    with torch.no_grad():
        while n < samples:
            m = min(batch, samples - n)
            u = torch.rand(B, m, D, generator=g, device=h.device)
            e2 = (nearest_error(u, h, offs) ** 2).sum(-1) / (D * vol[:, None] ** (2 / D))
            acc += e2.sum(1)
            acc2 += (e2 * e2).sum(1)
            n += m
    mean = acc / n
    var = acc2 / n - mean ** 2
    return mean, (var / n).sqrt()


def gram_to_basis(G: np.ndarray) -> np.ndarray:
    return np.linalg.cholesky(G)                # rows = basis vectors with this Gram matrix


def reduce_and_normalise(h: torch.Tensor):
    hn = h.detach().cpu().double().numpy()
    for b in range(hn.shape[0]):
        hn[b] = lll(hn[b])
        hn[b] /= abs(np.linalg.det(hn[b])) ** (1 / hn.shape[1])
    h.data.copy_(torch.from_numpy(hn).to(h))


@dataclass
class QuantConfig:
    dim: int
    trials: int = 32
    steps: int = 20000
    samples_per_step: int = 0        # 0 = auto (fits the memory budget)
    lr_start: float = 0.02
    lr_end: float = 2e-4
    polish_frac: float = 0.2         # last part: 4x samples per step, lr down to lr_polish
    lr_polish: float = 1e-5
    reduce_every: int = 100
    seed: int = 0


def search(cfg: QuantConfig, device="cuda", log=None):
    D, B = cfg.dim, cfg.trials
    torch.manual_seed(cfg.seed)
    offs = offsets(D, 1, device)
    M = cfg.samples_per_step or max(16, min(1024, (1 << 24) // (B * offs.shape[0] * D)))
    h = torch.eye(D, device=device) + 0.5 * torch.randn(B, D, D, device=device)
    reduce_and_normalise(h)
    h.requires_grad_(True)
    opt = torch.optim.Adam([h], lr=cfg.lr_start)
    main = int(cfg.steps * (1 - cfg.polish_frac))
    for step in range(cfg.steps):
        if step < main:
            lr = cfg.lr_start * (cfg.lr_end / cfg.lr_start) ** (step / max(1, main - 1))
            m = M
        else:   # polish: less gradient noise, smaller steps, so the lattice settles exactly
            lr = cfg.lr_end * (cfg.lr_polish / cfg.lr_end) ** ((step - main) / max(1, cfg.steps - main - 1))
            m = 4 * M
        for grp in opt.param_groups:
            grp["lr"] = lr
        u = torch.rand(B, m, D, device=device)
        e = nearest_error(u, h, offs)
        G = (e * e).sum(-1).mean(1) / (D * torch.linalg.det(h).abs() ** (2 / D))
        opt.zero_grad(set_to_none=True)
        G.sum().backward()
        opt.step()
        if (step + 1) % cfg.reduce_every == 0:
            reduce_and_normalise(h)
            opt = torch.optim.Adam([h], lr=lr)
        if log and step % max(1, cfg.steps // 10) == 0:
            log(f"  step {step:6d}  lr={lr:.1e}  G(batch est) min {G.min().item():.5f} median {G.median().item():.5f}")
    reduce_and_normalise(h)
    return h.detach()


def analyse(h: torch.Tensor, samples: int = 200_000):
    """Accurate G per result, ideal-lattice snapping and identification (duals included)."""
    D = h.shape[-1]
    mean, se = nsm(h, samples)
    out = []
    for b in range(h.shape[0]):
        r = idealize(np.zeros((1, D)), h[b].cpu().double().numpy(), shells_R2=2.0)
        ideal = r.get("ideal")
        out.append({"G": mean[b].item(), "G_se": se[b].item(),
                    "name": identify(ideal) if ideal else None,
                    "kissing": (ideal or r["relaxed"])["kissing"],
                    "gram": ideal["gram"] if ideal else None})
    return out


def reference_nsm(d: int, samples: int = 400_000, device="cuda") -> dict:
    """G of every catalogue lattice (and duals) in dimension d, by the same Monte Carlo."""
    names, hs = [], []
    for name, inv in catalogue(d, with_duals=True).items():
        names.append(name)
        hs.append(torch.tensor(gram_to_basis(np.array(inv["G"])), dtype=torch.float32))
    h = torch.stack(hs).to(device)
    reduce_and_normalise(h)
    mean, se = nsm(h, samples)
    return {n: (mean[i].item(), se[i].item()) for i, n in enumerate(names)}
