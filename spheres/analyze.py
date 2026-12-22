"""Measure what a relaxed configuration turned into.

* density: rescale so the closest pair just touches (hard spheres of diameter d_min) and
  compute the packing fraction  N * V_ball(d_min/2) / cell volume.
* fingerprint: for every point, the sorted distances to its neighbours out to
  `rcut` x d_min, in units of d_min. In a lattice every point has the SAME fingerprint
  (a few sharp shells: 1, sqrt2, sqrt3, 2 ...). In a random cloud the distances smear out.
* shells: the distinct neighbour distances with how many neighbours sit at each.
"""
from __future__ import annotations

import math

import torch

from .sim import ball_volume, image_shifts, pair_distances

KNOWN_DENSITY = {
    1: 1.0,
    2: math.pi / math.sqrt(12),     # hexagonal (A2), proven (Thue / Fejes Toth)
    3: math.pi / math.sqrt(18),     # FCC = HCP, proven (Kepler conjecture, Hales 1998/2017)
    4: math.pi**2 / 16,             # D4 lattice: best lattice (Korkine-Zolotarev 1877);
                                    # best of ALL packings in 4D is still unproven
}
KISSING = {1: 2, 2: 6, 3: 12, 4: 24}


def _dists(s, h, k):
    shifts = image_shifts(h.shape[-1], k, h.device, h.dtype)
    return pair_distances(s[None], h[None], shifts)[0]          # (N,N,S)


def neighbour_distances(s: torch.Tensor, h: torch.Tensor, rcut: float = 2.05):
    """Return (d_min, per-point sorted neighbour distances / d_min, each < rcut)."""
    s, h = s.double(), h.double()
    dmin = _dists(s, h, 2).min().item()
    # image range big enough that every neighbour within rcut*dmin is included:
    # plane spacing along cell row i is 1/||column i of h^-1||.
    inv_spacing = torch.linalg.inv(h).norm(dim=0).max().item()
    k = int(math.ceil(rcut * dmin * inv_spacing)) + 1
    r = _dists(s, h, k)
    dmin = r.min().item()
    N = s.shape[0]
    rows = []
    for i in range(N):
        ri = r[i].flatten() / dmin
        rows.append(torch.sort(ri[ri < rcut]).values.cpu())
    return dmin, rows


def density(s, h, dmin=None) -> float:
    s, h = s.double(), h.double()
    if dmin is None:
        dmin = _dists(s, h, 2).min().item()
    D = h.shape[-1]
    return s.shape[0] * ball_volume(D, dmin / 2) / torch.linalg.det(h).abs().item()


def shells(rows, tol: float = 0.02):
    """Group distances into shells. Returns list of (radius, mean count per point) and
    whether every point has the identical shell structure (a 'uniform' environment)."""
    allr = torch.cat(rows)
    if allr.numel() == 0:
        return [], True
    allr = torch.sort(allr).values
    centers, cur = [], [allr[0].item()]
    for v in allr[1:].tolist():
        if v - cur[-1] <= tol:
            cur.append(v)
        else:
            centers.append(sum(cur) / len(cur))
            cur = [v]
    centers.append(sum(cur) / len(cur))
    c = torch.tensor(centers, dtype=torch.float64)
    per_point = []
    for row in rows:
        idx = torch.argmin((row[:, None] - c[None]).abs(), dim=1)
        per_point.append(torch.bincount(idx, minlength=len(centers)))
    counts = torch.stack(per_point)                               # (N, n_shells)
    uniform = bool((counts == counts[0]).all())
    return [(centers[i], counts[:, i].double().mean().item()) for i in range(len(centers))], uniform


def describe(s, h, rcut: float = 2.05) -> dict:
    dmin, rows = neighbour_distances(s, h, rcut)
    sh, uniform = shells(rows)
    return {
        "density": density(s, h, dmin),
        "kissing": sh[0][1] if sh else 0,
        "uniform_environment": uniform,
        "shells": [(round(r, 4), round(c, 2)) for r, c in sh],
        "rows": rows,
    }


# ---------------------------------------------------------------- reference lattices
def reference_lattices(device="cpu") -> dict[int, dict[str, tuple]]:
    """Known optimal packings, as (fractional positions, cell) with min distance 1."""
    r2, r3 = math.sqrt(2), math.sqrt(3)
    t = lambda x: torch.tensor(x, dtype=torch.float64, device=device)
    refs = {
        1: {"Z (equal spacing)": (t([[0.0]]), t([[1.0]]))},
        2: {"hexagonal A2": (t([[0.0, 0.0]]), t([[1.0, 0.0], [0.5, r3 / 2]]))},
        3: {
            "FCC (D3)": (t([[0.0, 0.0, 0.0]]),
                         t([[1, 1, 0], [1, -1, 0], [0, 1, -1]]) / r2),
            "HCP": (t([[0, 0, 0], [1 / 3, 1 / 3, 0.5]]),
                    t([[1, 0, 0], [0.5, r3 / 2, 0], [0, 0, math.sqrt(8 / 3)]])),
        },
        4: {"D4 (24-cell)": (t([[0.0] * 4]),
                             t([[1, 1, 0, 0], [1, -1, 0, 0], [0, 1, -1, 0], [0, 0, 1, -1]]) / r2)},
    }
    return refs


def match_reference(desc: dict, dim: int, tol: float = 0.02) -> str | None:
    """Name of the reference packing whose shells (radius + count) match, if any."""
    for name, (s, h) in reference_lattices()[dim].items():
        ref = describe(s, h)
        a, b = desc["shells"], ref["shells"]
        if len(a) == len(b) and all(abs(x[0] - y[0]) < tol and abs(x[1] - y[1]) < 0.5
                                    for x, y in zip(a, b)):
            return name
    return None
