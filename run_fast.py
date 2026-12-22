"""Fast multi-replica runs: R independent systems per run, both modes.

    # pressure-driven spheres, 8 replicas, scan hold pressure across replicas
    .venv/bin/python run_fast.py --mode spheres --dim 4 --n 4096 --replicas 8 --hold-pstar 18 22 26 30
    # attractive atoms (Lennard-Jones, fixed box)
    .venv/bin/python run_fast.py --mode atoms --dim 4 --n 4096 --replicas 4
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from spheres.analyze import KNOWN_DENSITY, reference_lattices
from spheres.bulk import BulkConfig, Fingerprinter
from spheres.fast import FastConfig, FastSim
from spheres.fast_protocols import finalize, heal, hold_crystallize, score_all, staircase_condense

ATOM_FILL = {2: 0.6, 3: 0.45, 4: 0.35, 5: 0.3, 6: 0.25}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["spheres", "atoms"], required=True)
    ap.add_argument("--dim", type=int, required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--replicas", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    # spheres
    ap.add_argument("--hold-pstar", type=float, nargs="+", default=[22.0])
    ap.add_argument("--grow-pstar", type=float, default=0.0)
    ap.add_argument("--check-steps", type=int, default=10000)
    ap.add_argument("--max-steps", type=int, default=1000000)
    # atoms
    ap.add_argument("--fill", type=float, default=0.0)
    ap.add_argument("--T-hi", type=float, default=2.0)
    ap.add_argument("--T-lo", type=float, default=0.1)
    ap.add_argument("--levels", type=int, default=24)
    ap.add_argument("--level-steps", type=int, default=10000)
    ap.add_argument("--hold-max", type=int, default=400000)
    # healing
    ap.add_argument("--heal-cycles", type=int, default=20)
    ap.add_argument("--heal-steps", type=int, default=5000)
    ap.add_argument("--out", default="results/fast")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    D, R = args.dim, args.replicas
    tag = f"{args.mode}_D{D}_N{args.n}_R{R}_s{args.seed}"
    log = lambda m: print(m, flush=True)

    fp = Fingerprinter()
    if D in reference_lattices():
        fp.add_references(reference_lattices()[D], "cuda")
    thr, gphi = fp.calibrate_on_glass(BulkConfig(dim=D, n=args.n, seed=args.seed))
    log(f"=== {tag}: glass-calibrated ordered threshold {thr:.3f} (glass phi {gphi:.3f})")
    t0 = time.time()

    if args.mode == "spheres":
        cfg = FastConfig(dim=D, n=args.n, replicas=R, seed=args.seed)
        sim = FastSim(cfg)
        ps = [args.hold_pstar[r % len(args.hold_pstar)] for r in range(R)]
        log(f"  hold P* per replica: {ps}")
        grow = hold_crystallize(sim, fp, ps, args.check_steps, args.max_steps,
                                grow_pstar=args.grow_pstar, log=log)
        P = cfg.P
        sim.run(10000, lambda t: P / (torch.tensor(ps) * (60 / torch.tensor(ps)) ** t), lambda t: P)
        heal_T = lambda t: torch.full((R,), P / (2 * (30 / 2) ** t))   # melt the ball (P*=2), cool to P*=30
        extra = {"hold_pstar": ps, "nucleation_step": grow["nucleation_step"], "grow": grow["history"]}
    else:
        cfg = FastConfig(dim=D, n=args.n, replicas=R, seed=args.seed, potential="lj",
                         barostat=False, phi0=args.fill or ATOM_FILL[D])
        sim = FastSim(cfg)
        cond = staircase_condense(sim, fp, args.T_hi, args.T_lo, args.levels, args.level_steps,
                                  args.hold_max, log=log)
        Tn = torch.tensor([t if t is not None else args.T_hi for t in cond["T_nucleation"]])
        heal_T = lambda t: 1.3 * Tn * (0.5 / 1.3) ** t
        extra = {"T_nucleation": cond["T_nucleation"], "condense": cond["history"]}

    before = score_all(sim, fp, quench_steps=3000, keep_state=False)
    log(f"  crystallised ({time.time() - t0:.0f}s): ordered "
        + " ".join(f"{r['summary']['ordered_fraction']:.2f}" for r in before))
    hh = heal(sim, fp, args.heal_cycles, args.heal_steps, heal_T, log=log)
    after = score_all(sim, fp, quench_steps=3000, keep_state=False)
    dens = None
    if args.mode == "spheres":
        finalize(sim)
        dens = sim.phi.tolist()
    rows = []
    for r in range(R):
        row = {"replica": r, "before_heal": before[r]["summary"], "after_heal": after[r]["summary"]}
        if dens:
            row["final_density"] = dens[r]
        rows.append(row)
        log(f"  replica {r}: ordered {before[r]['summary']['ordered_fraction']:.2f} -> "
            f"{after[r]['summary']['ordered_fraction']:.2f}  shell {after[r]['summary']['typical_shell_count']:.0f}"
            + (f"  density {dens[r]:.4f}" if dens else "")
            + "  " + " ".join(f"{k[5:]}={v:.2f}" for k, v in after[r]["summary"].items() if k.startswith("frac_")))
    report = {"args": vars(args), "seconds": round(time.time() - t0), "ordered_threshold": thr,
              "known_best_density": KNOWN_DENSITY.get(D), "replicas": rows, "heal": hh, **extra}
    (out / f"{tag}.json").write_text(json.dumps(report, indent=1))
    log(f"wrote {out / (tag + '.json')}  ({report['seconds']}s)")


if __name__ == "__main__":
    main()
