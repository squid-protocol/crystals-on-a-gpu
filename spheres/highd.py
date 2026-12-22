"""High-dimensional lattice search: one point per cell, any dimension (tested to 12).

Each trial is a lattice basis h (D x D). Energy = soft repulsion over a short list of lattice
vectors + pressure * cell volume, minimised with annealed noise, many trials batched on the
GPU (same physics as sim.py with N = 1).

Short list: every `reduce_every` steps each basis is LLL-reduced (numpy, per trial) and the
lattice vectors n @ h with n in {-1,0,1}^D (one of each +- pair) are evaluated without
gradients; the `keep` shortest per trial form the list used for the energy until the next
rebuild. If that list ever misses a vector the search is only less efficient: final
densities come from exact enumeration (lattice_id), so a miss cannot fake a dense result.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import torch

from .lattice_id import idealize, identify, lll, signature
from .sim import ball_volume


def half_cube(d: int, device) -> torch.Tensor:
    """{-1,0,1}^d minus 0, one representative of each +-pair: (3^d - 1)/2 vectors."""
    pts = torch.tensor(list(itertools.product((-1, 0, 1), repeat=d)), dtype=torch.float32)
    first = torch.argmax((pts != 0).int(), dim=1)
    keep = pts[torch.arange(len(pts)), first] > 0
    return pts[keep].to(device)


@dataclass
class HighDConfig:
    dim: int
    trials: int = 64
    steps: int = 6000
    keep: int = 0                    # short-list length (0 = auto)
    start_density: float = 0.0       # 0 = auto (a quarter of the best known)
    p_start: float = 0.1
    p_end: float = 1e-4
    noise_start: float = 0.08
    lr: float = 3e-3
    quench_frac: float = 0.3
    reduce_every: int = 50
    seed: int = 0


def _rebuild(h: torch.Tensor, cand: torch.Tensor, keep: int, chunk: int = 1 << 15):
    """LLL-reduce each basis (in place) and return the `keep` shortest candidate vectors."""
    hn = h.detach().cpu().double().numpy()
    for b in range(hn.shape[0]):
        hn[b] = lll(hn[b])
    h.data.copy_(torch.from_numpy(hn).to(h))
    B = h.shape[0]
    best_d = torch.full((B, keep), float("inf"), device=h.device)
    best_i = torch.zeros((B, keep), dtype=torch.long, device=h.device)
    with torch.no_grad():
        for a in range(0, cand.shape[0], chunk):
            c = cand[a:a + chunk]                                  # (C,D)
            v = torch.einsum("cd,bde->bce", c, h)                  # (B,C,D)
            d2 = (v * v).sum(-1)
            idx = torch.arange(a, a + c.shape[0], device=h.device).expand(B, -1)
            allv = torch.cat([best_d, d2], 1)
            alli = torch.cat([best_i, idx], 1)
            best_d, pos = torch.topk(allv, keep, dim=1, largest=False)
            best_i = torch.gather(alli, 1, pos)
    return cand[best_i]                                            # (B,keep,D)


def relax_lattices(cfg: HighDConfig, device="cuda", log=None, on_step=None, every: int = 0):
    """on_step(step, r, h): optional callback every `every` steps (r = candidate lengths, h = bases)."""
    D, B = cfg.dim, cfg.trials
    g = torch.Generator(device=device).manual_seed(cfg.seed)
    cand = half_cube(D, device)
    keep = cfg.keep or min(cand.shape[0], 4 * (3 ** min(D, 7)))
    phi0 = cfg.start_density or 0.25 * ball_volume(D, 0.5) / 2 ** (D / 2)   # ~quarter of D_n-ish
    side = (ball_volume(D, 0.5) / phi0) ** (1 / D)
    h = side * (torch.eye(D, device=device) + 0.3 * (torch.rand(B, D, D, generator=g, device=device) - 0.5))
    h.requires_grad_(True)
    nl = _rebuild(h, cand, keep)
    noisy = int(cfg.steps * (1 - cfg.quench_frac))

    def new_opt():
        scale = torch.linalg.det(h.detach()).abs().pow(1 / D).median().item()
        return torch.optim.Adam([h], lr=cfg.lr * scale)

    opt = new_opt()
    for step in range(cfg.steps):
        t = step / max(1, cfg.steps - 1)
        P = cfg.p_start * (cfg.p_end / cfg.p_start) ** t
        opt.zero_grad(set_to_none=True)
        v = torch.einsum("bkd,bde->bke", nl, h)
        r = v.norm(dim=-1)
        U = 0.5 * (torch.relu(1 - r) ** 2).sum(1)                  # each +- pair once
        H = U + P * torch.linalg.det(h).abs()
        H.sum().backward()
        if step >= noisy:
            for grp in opt.param_groups:
                grp["lr"] = grp["lr"] * 0.999
        opt.step()
        with torch.no_grad():
            if step < noisy:
                T = cfg.noise_start * (1 - step / noisy) ** 2
                h.mul_(1 + 0.1 * T * torch.randn(h.shape, generator=g, device=device))
            if (step + 1) % cfg.reduce_every == 0:
                nl = _rebuild(h, cand, keep)
                lrs = [grp["lr"] for grp in opt.param_groups]
                opt = new_opt()
                for grp, lr in zip(opt.param_groups, lrs):
                    grp["lr"] = lr
        if on_step is not None and every and step % every == 0:
            on_step(step, r.detach(), h.detach())
        if log and step % max(1, cfg.steps // 10) == 0:
            log(f"  step {step:6d} P={P:.1e} U/trial={U.mean().item():.2e}")
    _rebuild(h, cand, keep)
    return h.detach()


def analyse(h: torch.Tensor, shells_R2: float = 2.0):
    """Exact density/kissing per trial (enumeration), ideal-lattice snapping, grouping."""
    D = h.shape[-1]
    out = []
    for b in range(h.shape[0]):
        r = idealize(np.zeros((1, D)), h[b].cpu().double().numpy(), shells_R2=shells_R2)
        rel = r["relaxed"]
        ideal = r["ideal"]
        best = ideal or rel
        out.append({"density": rel["density"], "kissing": rel["kissing"],
                    "ideal_density": ideal["density"] if ideal else None,
                    "ideal_kissing": ideal["kissing"] if ideal else None,
                    "name": identify(ideal) if ideal else None,
                    "gram": ideal["gram"] if ideal else None,
                    "signature": signature(best, 3)})
    groups: dict = {}
    for o in out:
        k = o["signature"]
        grp = groups.setdefault(k, {"count": 0, "name": o["name"], "density": o["ideal_density"] or o["density"],
                                    "kissing": o["ideal_kissing"] or o["kissing"], "example_gram": o["gram"]})
        grp["count"] += 1
        grp["name"] = grp["name"] or o["name"]
    ranked = sorted(groups.values(), key=lambda gp: -gp["density"])
    return out, ranked
