"""Batched GPU relaxation of soft spheres in a deformable periodic cell.

Model
-----
Each trial is N points in a D-dimensional periodic cell whose edge vectors are the rows
of a D x D matrix h. Positions are fractional coordinates s in [0,1)^D, so the real
position is x = s @ h. Changing h stretches and shears the whole cell, points included.

Energy (all trials independent, run as one batch):
    U = sum over pairs (incl. periodic images) of 1/2 * max(0, 1 - r)^2
        -> purely repulsive "soft spheres" of diameter 1: they only push when overlapping.
    H = U + P * volume
        -> the pressure P rewards a small cell; repulsion stops collapse.

Minimising H with noise (annealed "temperature") and a pressure that is lowered over time
squeezes a random gas into a packing. As P -> 0 the overlaps vanish and the result is a
hard-sphere packing whose density we can compare with the known optimum.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import torch


def ball_volume(d: int, r: float = 1.0) -> float:
    return math.pi ** (d / 2) / math.gamma(d / 2 + 1) * r**d


def image_shifts(d: int, k: int, device, dtype=torch.float32) -> torch.Tensor:
    """All integer shift vectors in {-k..k}^d, shape (S, d)."""
    rng = range(-k, k + 1)
    return torch.tensor(list(itertools.product(rng, repeat=d)), dtype=dtype, device=device)


def pair_distances(s: torch.Tensor, h: torch.Tensor, shifts: torch.Tensor) -> torch.Tensor:
    """Distances between every point and every periodic image of every point.

    s: (B,N,D) fractional, h: (B,D,D), shifts: (S,D). Returns (B,N,N,S); the self pair
    with zero shift is set to +inf.
    """
    B, N, D = s.shape
    ds = s[:, None, :, :] - s[:, :, None, :]          # (B,N,N,D)  s_j - s_i
    ds = ds - torch.round(ds)
    ds = ds[:, :, :, None, :] + shifts                 # (B,N,N,S,D)
    r = ds @ h[:, None, None]                          # (B,N,N,S,D) cartesian
    d2 = (r * r).sum(-1)
    zero = (shifts.abs().sum(-1) == 0)                 # (S,)
    eye = torch.eye(N, dtype=torch.bool, device=s.device)
    self_mask = eye[:, :, None] & zero[None, None, :]  # (N,N,S)
    d2 = torch.where(self_mask, torch.full_like(d2, float("inf")), d2)
    return torch.sqrt(d2.clamp_min(1e-12))


def enthalpy(s, h, shifts, pressure):
    r = pair_distances(s, h, shifts)
    overlap = torch.relu(1.0 - r)
    U = 0.25 * (overlap * overlap).sum(dim=(1, 2, 3))  # 1/2 * 1/2 (each pair counted twice)
    V = torch.linalg.det(h).abs()
    return U + pressure * V, U, V


@torch.no_grad()
def reduce_cell(s: torch.Tensor, h: torch.Tensor, sweeps: int = 3) -> None:
    """In-place pairwise (Gauss/LLL-style) size reduction of the cell rows.

    Keeps the cell from becoming a long thin sliver, so a small image range stays valid.
    Row i -= k * row j is a unimodular change of basis; fractional coords follow as
    s_j += k * s_i so the real positions are unchanged.
    """
    B, N, D = s.shape
    for _ in range(sweeps):
        for i in range(D):
            for j in range(D):
                if i == j:
                    continue
                hi, hj = h[:, i, :], h[:, j, :]
                k = torch.round((hi * hj).sum(-1) / (hj * hj).sum(-1).clamp_min(1e-12))
                h[:, i, :] = hi - k[:, None] * hj
                s[:, :, j] = s[:, :, j] + k[:, None] * s[:, :, i]
    s.remainder_(1.0)


@dataclass
class RelaxConfig:
    dim: int
    n_points: int
    trials: int = 256
    steps: int = 6000
    image_range: int = 2
    start_density: float = 0.05     # packing fraction of the initial random gas
    p_start: float = 0.1
    p_end: float = 1e-4
    noise_start: float = 0.08       # cartesian kick per step, in sphere diameters
    lr: float = 3e-3
    quench_frac: float = 0.3        # last fraction of steps: no noise, pure minimisation
    reduce_every: int = 100
    seed: int = 0


def random_start(cfg: RelaxConfig, device):
    g = torch.Generator(device=device).manual_seed(cfg.seed)
    B, N, D = cfg.trials, cfg.n_points, cfg.dim
    s = torch.rand(B, N, D, generator=g, device=device)
    vol = N * ball_volume(D, 0.5) / cfg.start_density
    side = vol ** (1.0 / D)
    shear = 0.2 * (torch.rand(B, D, D, generator=g, device=device) - 0.5)
    h = side * (torch.eye(D, device=device) + shear)
    return s, h


def relax(cfg: RelaxConfig, device="cuda", log_every: int = 0):
    """Run cfg.trials independent random-start relaxations. Returns (s, h) on device."""
    s, h = random_start(cfg, device)
    shifts = image_shifts(cfg.dim, cfg.image_range, device)
    g = torch.Generator(device=device).manual_seed(cfg.seed + 1)
    noisy_steps = int(cfg.steps * (1 - cfg.quench_frac))

    s.requires_grad_(True)
    h.requires_grad_(True)

    def cell_scale():
        # Adam moves each parameter by ~lr per step. Fractional coords live in [0,1), but the
        # cell edges are lengths, so scale their step by the current cell size: the cell then
        # shrinks by a fixed *fraction* per step, however large it started.
        with torch.no_grad():
            return torch.linalg.det(h).abs().pow(1.0 / cfg.dim).median().item()

    def new_opt():
        return torch.optim.Adam([{"params": [s], "scale": 1.0},
                                 {"params": [h], "scale": cell_scale()}], lr=cfg.lr)

    opt = new_opt()
    for step in range(cfg.steps):
        t = step / max(1, cfg.steps - 1)
        P = cfg.p_start * (cfg.p_end / cfg.p_start) ** t   # geometric pressure decay
        lr = cfg.lr * (0.1 if step >= noisy_steps else 1.0)
        for grp in opt.param_groups:
            grp["lr"] = lr * grp["scale"]
        opt.zero_grad(set_to_none=True)
        H, U, V = enthalpy(s, h, shifts, P)
        H.sum().backward()
        opt.step()
        with torch.no_grad():
            if step < noisy_steps:
                T = cfg.noise_start * (1 - step / noisy_steps) ** 2
                kick = T * torch.randn(s.shape, generator=g, device=device)
                s += kick @ torch.linalg.inv(h)          # cartesian kick -> fractional
                h *= 1 + 0.1 * T * torch.randn(h.shape, generator=g, device=device)
            if (step + 1) % cfg.reduce_every == 0:
                reduce_cell(s.data, h.data)
                opt = new_opt()
        if log_every and step % log_every == 0:
            print(f"  step {step:6d} P={P:.2e} U={U.mean():.3e} V={V.mean():.3f}")
    with torch.no_grad():
        reduce_cell(s.data, h.data)
    return s.detach(), h.detach()
