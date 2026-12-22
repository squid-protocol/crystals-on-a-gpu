"""Attractive 'atoms' mode: Lennard-Jones points in a FIXED box, no external pressure.

A hot gas is cooled in temperature steps; when the order score jumps (a crystal nucleus
formed), that temperature is held while the crystal grows, then cooling continues.
Then local-reheat healing (keep a change only if the energy drops).
This is an independent cross-check of the pressure-driven sphere results.

    .venv/bin/python run_atoms.py --dims 2 3
    .venv/bin/python run_atoms.py --dims 4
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

from run_bulk import snapshot_2d
from spheres.analyze import reference_lattices
from spheres.bulk import Bulk, BulkConfig, Fingerprinter

DEFAULT_N = {2: 2000, 3: 4000, 4: 8000}
# box filling (sphere-volume fraction): enough material for a bulk crystal plus some vapour
DEFAULT_PHI = {2: 0.6, 3: 0.45, 4: 0.35}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--phi", type=float, default=0.0)
    ap.add_argument("--T-hi", type=float, default=2.0)
    ap.add_argument("--T-lo", type=float, default=0.1)
    ap.add_argument("--levels", type=int, default=24)
    ap.add_argument("--level-steps", type=int, default=20000)
    ap.add_argument("--heal-cycles", type=int, default=20)
    ap.add_argument("--heal-steps", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/atoms")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for D in args.dims:
        N = args.n or DEFAULT_N[D]
        cfg = BulkConfig(dim=D, n=N, seed=args.seed, phi0=args.phi or DEFAULT_PHI[D],
                         potential="lj", barostat=False, dt=0.001, skin=0.4,
                         quench_steps=3000, heal_cycles=args.heal_cycles, heal_steps=args.heal_steps,
                         heal_radius=(3.0, 8.0))
        fp = Fingerprinter()
        fp.add_references(reference_lattices()[D], "cuda")
        t0 = time.time()
        log = lambda m: print(m, flush=True)
        log(f"=== atoms D={D} N={N} box filling={cfg.phi0}")
        thr, _ = fp.calibrate_on_glass(cfg)
        log(f"  ordered threshold (glass-calibrated) = {thr:.3f}")
        b = Bulk(cfg)
        r0 = fp(b)
        hist = b.condense(fp, T_hi=args.T_hi, T_lo=args.T_lo, levels=args.levels,
                          level_steps=args.level_steps, log=log)
        b.quench()
        r1 = fp(b)
        st1 = b.state()
        log(f"  after condensing: {r1['summary']}  ({time.time() - t0:.0f}s)")
        heal = b.heal(fp, log=log)
        r2 = fp(b)
        log(f"  after healing: {r2['summary']}  ({time.time() - t0:.0f}s)")
        row = {"dim": D, "n": N, "box_filling": cfg.phi0, "T_nucleation": b.T_nuc,
               "seconds": round(time.time() - t0), "ordered_threshold": thr,
               "after_condensing": r1["summary"], "after_healing": r2["summary"],
               "condense_history": hist, "heal_history": heal}
        (out / f"report_D{D}.json").write_text(json.dumps(row, indent=1))

        grid = torch.arange(fp.rmin, fp.rmax, fp.bin_w)[: r0["typical"].numel()] + fp.bin_w / 2
        agrid = torch.linspace(-1, 1, fp.angle_bins + 1)[:-1] + 1 / fp.angle_bins
        fig, axes = plt.subplots(1, 3, figsize=(16, 3.8))
        for r, lab, col in [(r1, "after condensing", "#68a0d6"), (r2, "after healing", "#1a4e8a")]:
            axes[0].plot(grid, r["profiles"].mean(0).cpu(), color=col, label=lab)
            axes[1].plot(agrid, r["typical_angles"].cpu(), color=col, label=lab)
        for name, prof in fp.references.items():
            axes[1].plot(agrid, prof.cpu(), ls=":", label=f"ideal {name}")
        axes[0].set(xlabel="distance / nearest-neighbour distance", ylabel="neighbours per point per bin",
                    title=f"atoms D={D}: distance fingerprint")
        axes[1].set(xlabel="cos(angle) between first-shell neighbours", ylabel="pairs per point per bin",
                    title="bond-angle fingerprint (typical point)")
        axes[0].legend(fontsize=7); axes[1].legend(fontsize=7)
        cool = [h for h in hist if h["phase"] == "cool"]
        axes[2].plot([h["T"] for h in cool], [h["ordered_fraction"] for h in cool], "o-", color="#1a4e8a")
        axes[2].invert_xaxis()
        axes[2].set(xlabel="temperature (cooling ->)", ylabel="fraction ordered",
                    title=f"staircase cooling; nucleation at T={b.T_nuc}")
        fig.tight_layout()
        fig.savefig(out / f"atoms_D{D}.png", dpi=130)
        plt.close(fig)
        if D == 2:
            fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
            c1 = Bulk(cfg); c1.restore(st1)
            snapshot_2d(axes[0], c1, r1["disorder"], f"after condensing: {r1['summary']['ordered_fraction']:.0%} ordered")
            sc = snapshot_2d(axes[1], b, r2["disorder"], f"after healing: {r2['summary']['ordered_fraction']:.0%} ordered")
            fig.colorbar(sc, ax=axes, shrink=0.7, label="disorder")
            fig.savefig(out / "snapshot_D2.png", dpi=130)
            plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
