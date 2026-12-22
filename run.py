"""Sweep dimensions x points-per-cell, many random starts each; report and plot.

    .venv/bin/python run.py                          # D = 1..4, defaults
    .venv/bin/python run.py --dims 4 --n 1 2 4 8 16 --trials 512 --steps 6000
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from spheres.analyze import KNOWN_DENSITY, KISSING, describe, density, match_reference, reference_lattices
from spheres.sim import RelaxConfig, image_shifts, pair_distances, relax


def random_cloud_profile(dim: int, n: int = 400, rcut: float = 2.5, seed: int = 0):
    """Neighbour distances of a uniformly random cloud, in units of mean nearest-neighbour
    distance: the 'no structure' baseline."""
    g = torch.Generator().manual_seed(seed)
    s = torch.rand(1, n, dim, generator=g, dtype=torch.float64)
    h = torch.eye(dim, dtype=torch.float64)[None] * 1.0
    r = pair_distances(s, h, image_shifts(dim, 1, "cpu", torch.float64))[0]   # (n,n,S)
    r = r.reshape(n, -1)
    nn = r.min(dim=1).values.mean()
    r = r / nn
    return r[r < rcut]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--n", type=int, nargs="+", default=[1, 2, 3, 4, 6, 8])
    ap.add_argument("--trials", type=int, default=256)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    summary, best_per_dim = [], {}
    for D in args.dims:
        for N in args.n:
            cfg = RelaxConfig(dim=D, n_points=N, trials=args.trials, steps=args.steps, seed=args.seed)
            t0 = time.time()
            s, h = relax(cfg)
            torch.cuda.synchronize()
            dens = torch.tensor([density(s[i], h[i]) for i in range(cfg.trials)])
            hit = dens >= 0.999 * KNOWN_DENSITY[D]
            best = int(dens.argmax())
            d = describe(s[best], h[best])
            # what did the successful trials turn into?
            kinds: dict[str, int] = {}
            for i in torch.nonzero(hit).flatten().tolist()[:64]:
                name = match_reference(describe(s[i], h[i]), D) or "other optimum"
                kinds[name] = kinds.get(name, 0) + 1
            row = {
                "dim": D, "n_per_cell": N, "trials": cfg.trials, "steps": cfg.steps,
                "seconds": round(time.time() - t0, 1),
                "known_density": KNOWN_DENSITY[D], "best_density": dens.max().item(),
                "median_density": dens.median().item(),
                "success_rate": hit.float().mean().item(),
                "best_match": match_reference(d, D), "best_kissing": d["kissing"],
                "best_uniform_environment": d["uniform_environment"],
                "best_shells": d["shells"], "optimum_kinds_sampled": kinds,
            }
            summary.append(row)
            print(f"D={D} N={N:2d}  {row['seconds']:6.1f}s  best={row['best_density']:.5f} "
                  f"(known {KNOWN_DENSITY[D]:.5f})  median={row['median_density']:.4f}  "
                  f"success={row['success_rate']:6.1%}  -> {row['best_match']}  kinds={kinds}",
                  flush=True)
            if D not in best_per_dim or row["best_density"] > best_per_dim[D][0]:
                best_per_dim[D] = (row["best_density"], d)

    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    lines = ["| D | pts/cell | trials | best density | known | median | success | best structure | kissing |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in summary:
        lines.append(f"| {r['dim']} | {r['n_per_cell']} | {r['trials']} | {r['best_density']:.5f} | "
                     f"{r['known_density']:.5f} | {r['median_density']:.4f} | {r['success_rate']:.1%} | "
                     f"{r['best_match']} | {r['best_kissing']:.0f} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")

    # ---- fingerprint plot: random cloud vs relaxed best, per dimension
    dims = sorted(best_per_dim)
    fig, axes = plt.subplots(len(dims), 1, figsize=(9, 2.6 * len(dims)), squeeze=False)
    for ax, D in zip(axes[:, 0], dims):
        rnd = random_cloud_profile(D)
        rows = best_per_dim[D][1]["rows"]
        relaxed = torch.cat(rows)
        bins = torch.linspace(0, 2.5, 251)
        w_r = torch.full_like(rnd, 1.0 / 400)
        w_x = torch.full_like(relaxed, 1.0 / len(rows))
        ax.hist(rnd.numpy(), bins=bins.numpy(), weights=w_r.numpy(), color="#9aa5b1",
                label="random cloud (start)")
        ax.hist(relaxed.numpy(), bins=bins.numpy(), weights=w_x.numpy(), color="#2b6cb0",
                label="relaxed best")
        for name, (rs, rh) in reference_lattices()[D].items():
            for rad, _ in describe(rs, rh, rcut=2.5)["shells"]:
                ax.axvline(rad, color="#c05621", lw=0.8, ls=":")
        ax.set_title(f"D={D}: neighbours per point vs distance "
                     f"(density {best_per_dim[D][0]:.4f}, known {KNOWN_DENSITY[D]:.4f}, "
                     f"kissing {best_per_dim[D][1]['kissing']:.0f}/{KISSING[D]})", fontsize=9)
        ax.set_xlabel("distance / nearest-neighbour distance")
        ax.set_ylabel("neighbours per point")
        ax.set_xlim(0, 2.5)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fingerprints.png", dpi=130)

    # ---- success rate vs points per cell
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for D in dims:
        rs = [r for r in summary if r["dim"] == D]
        ax.plot([r["n_per_cell"] for r in rs], [100 * r["success_rate"] for r in rs], "o-", label=f"D={D}")
    ax.set_xlabel("points per periodic cell")
    ax.set_ylabel("% of random starts reaching optimum")
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "success.png", dpi=130)
    print(f"wrote {out}/summary.md, summary.json, fingerprints.png, success.png")


if __name__ == "__main__":
    main()
