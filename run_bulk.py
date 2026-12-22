"""Large-system crystallisation: random gas -> cool -> local-reheat healing -> report.

    .venv/bin/python run_bulk.py --dims 2 3
    .venv/bin/python run_bulk.py --dims 4 --n 8000 --anneal-steps 150000 --heal-cycles 40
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

from spheres.analyze import KNOWN_DENSITY, reference_lattices
from spheres.bulk import Bulk, BulkConfig, Fingerprinter

DEFAULT_N = {1: 500, 2: 2000, 3: 4000, 4: 8000}
# hold pressures found by experiment (3D: nucleates in ~250k steps at P*=22, N=2000)
DEFAULT_HOLD = {2: 12.0, 3: 22.0, 4: 25.0}


def kissing_estimate(fp: Fingerprinter, typical: torch.Tensor) -> float:
    """Neighbours under the first peak of the typical profile (up to 1.2 x nn distance)."""
    nb = int(round((1.2 - fp.rmin) / fp.bin_w))
    return typical[:nb].sum().item()


def snapshot_2d(ax, sysm, disorder, title):
    x = (sysm.s @ sysm.h).cpu()
    sc = ax.scatter(x[:, 0], x[:, 1], c=disorder.cpu().clamp(0, 0.6), s=4, cmap="viridis_r", vmin=0, vmax=0.6)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
    return sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--n", type=int, default=0, help="points (default depends on dimension)")
    ap.add_argument("--anneal-steps", type=int, default=40000)
    ap.add_argument("--heal-cycles", type=int, default=40)
    ap.add_argument("--heal-steps", type=int, default=5000)
    ap.add_argument("--heal-radius", type=float, nargs=2, default=[3.0, 8.0])
    ap.add_argument("--hold-pstar", type=float, default=0.0,
                    help="crystallise by holding at this reduced pressure P/T (0 = per-dim default)")
    ap.add_argument("--hold-max", type=int, default=1500000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/bulk")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    report = []
    for D in args.dims:
        N = args.n or DEFAULT_N[D]
        cfg = BulkConfig(dim=D, n=N, seed=args.seed, anneal_steps=args.anneal_steps,
                         heal_cycles=args.heal_cycles, heal_steps=args.heal_steps,
                         heal_radius=tuple(args.heal_radius),
                         hold_pstar=args.hold_pstar or DEFAULT_HOLD[D], hold_max=args.hold_max)
        fp = Fingerprinter()
        fp.add_references(reference_lattices()[D], "cuda")
        t0 = time.time()
        print(f"=== D={D} N={N}", flush=True)
        thr, gphi = fp.calibrate_on_glass(cfg)
        print(f"  glass baseline phi={gphi:.4f}; ordered threshold = {thr:.3f}", flush=True)
        b = Bulk(cfg)
        r0 = fp(b)

        hold_hist = b.crystallize(fp)
        b.quench()
        r1 = fp(b)
        st1 = b.state()
        print(f"  after cooling: phi={b.phi:.4f} {r1['summary']}  ({time.time() - t0:.0f}s)", flush=True)

        hist = b.heal(fp)
        r2 = fp(b)
        print(f"  after healing: phi={b.phi:.4f} {r2['summary']}  ({time.time() - t0:.0f}s)", flush=True)

        # near-hard-sphere density: same configurations at vanishing pressure
        b_cool = Bulk(cfg); b_cool.restore(st1); b_cool.finalize()
        b.finalize()
        row = {
            "dim": D, "n": N, "seconds": round(time.time() - t0),
            "known_best_density": KNOWN_DENSITY[D],
            "density_after_cooling": b_cool.phi, "density_after_healing": b.phi,
            "cooling": r1["summary"], "healing": r2["summary"],
            "kissing_estimate": kissing_estimate(fp, r2["typical"]),
            "heal_accepted": sum(1 for h in hist if h["accepted"]),
            "ordered_threshold": thr, "glass_baseline_density_at_P": gphi,
            "heal_history": hist, "hold_history": hold_hist, "hold_pstar": cfg.hold_pstar,
        }
        report.append(row)
        print(f"  final density cooled={b_cool.phi:.4f} healed={b.phi:.4f} "
              f"(best known {KNOWN_DENSITY[D]:.4f}); kissing ~{row['kissing_estimate']:.1f}", flush=True)

        # ---- plots
        grid = torch.arange(fp.rmin, fp.rmax, fp.bin_w)[: r0["typical"].numel()] + fp.bin_w / 2
        fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
        ax = axes[0]
        for r, lab, col in [(r0, "random gas (start)", "#9aa5b1"), (r1, "after cooling", "#68a0d6"),
                            (r2, "after local-reheat healing", "#1a4e8a")]:
            ax.plot(grid, r["profiles"].mean(0).cpu(), color=col, label=lab, lw=1.4)
        ax.set_xlabel("distance / nearest-neighbour distance")
        ax.set_ylabel("neighbours per point per bin")
        ax.set_title(f"D={D}, N={N}: neighbour-distance fingerprint", fontsize=10)
        ax.legend(fontsize=7)
        ax = axes[1]
        cyc = [h["cycle"] for h in hist]
        ax.plot(cyc, [h["ordered_fraction"] for h in hist], "o-", color="#1a4e8a", label="ordered fraction")
        ax.set_xlabel("healing cycle")
        ax.set_ylabel("fraction of points ordered")
        ax2 = ax.twinx()
        ax2.plot(cyc, [h["enthalpy_per_n"] for h in hist], "s--", color="#c05621", ms=3, label="enthalpy / N")
        ax2.set_ylabel("enthalpy per point (lower = better)")
        ax.set_title("local reheating: keep a mutation only if enthalpy drops", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / f"bulk_D{D}.png", dpi=130)
        plt.close(fig)

        if D == 2:
            fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
            snapshot_2d(axes[0], _with_state(cfg, st1), r1["disorder"],
                        f"after cooling: {r1['summary']['ordered_fraction']:.0%} ordered")
            sc = snapshot_2d(axes[1], b, fp(b)["disorder"],
                             f"after healing: {r2['summary']['ordered_fraction']:.0%} ordered")
            fig.colorbar(sc, ax=axes, shrink=0.7, label="disorder (0 = typical environment)")
            fig.savefig(out / "snapshot_D2.png", dpi=130)
            plt.close(fig)

    (out / f"report_D{''.join(map(str, args.dims))}.json").write_text(json.dumps(report, indent=1))
    print(f"wrote {out}/report_D*.json and plots")


def _with_state(cfg, st):
    b = Bulk(cfg)
    b.restore(st)
    return b


if __name__ == "__main__":
    main()
