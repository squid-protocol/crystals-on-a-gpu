"""Crystallisation protocols for the fast multi-replica engine. Every replica keeps its own
history and makes its own decisions (when it nucleated, which healing moves it keeps).

All decisions use only the reference-free order score (Fingerprinter with a
glass-calibrated threshold); known lattices are used only to label results.
"""
from __future__ import annotations

import torch

from .bulk import Fingerprinter
from .fast import FastSim


def score_all(sim: FastSim, fp: Fingerprinter, quench_steps: int = 1500, keep_state=True):
    """Quench a copy of every replica and score it. Returns list of fp results."""
    st = sim.state() if keep_state else None
    sim.quench(quench_steps)
    res = [fp(sim.replica(r)) for r in range(sim.cfg.replicas)]
    if keep_state:
        sim.restore(st)
    return res


def hold_crystallize(sim: FastSim, fp: Fingerprinter, hold_pstar, check_steps: int,
                     max_steps: int, grow_pstar: float = 0.0, pstar_start: float = 2.0,
                     compress_steps: int = 5000, log=print):
    """Soft spheres: compress to P*=hold_pstar, hold; per replica, once its ordered fraction
    passes 0.25 optionally drop to grow_pstar (gentle growth). A replica is 'done' when its
    order is above 0.5 and stopped rising for two checks. Stops when all are done."""
    R, P = sim.cfg.replicas, sim.cfg.P
    # hold_pstar: one value, or one per replica (a scan of starting conditions in one run)
    ps = torch.as_tensor(hold_pstar, dtype=torch.float32).expand(R).clone().to(sim.dev)
    ps0 = ps.clone()
    sim.run(compress_steps, lambda t: P / (pstar_start * (ps0 / pstar_start) ** t), lambda t: P)
    best = torch.zeros(R)
    stale = torch.zeros(R, dtype=torch.long)
    grown = torch.zeros(R, dtype=torch.bool)
    nuc_step = [None] * R
    hist, steps = [], 0
    while steps < max_steps:
        sim.run(check_steps, lambda t: P / ps, lambda t: P)
        steps += check_steps
        res = score_all(sim, fp)
        f = torch.tensor([r["summary"]["ordered_fraction"] for r in res])
        hist.append({"steps": steps, "ordered": f.tolist(), "phi": sim.phi.tolist(), "pstar": ps.tolist()})
        for r in range(R):
            if nuc_step[r] is None and f[r] > 0.25:
                nuc_step[r] = steps
                if grow_pstar:
                    ps[r] = grow_pstar
                    grown[r] = True
            if f[r] > best[r] + 0.02:
                best[r], stale[r] = f[r], 0
            else:
                stale[r] += 1
        done = (best > 0.5) & (stale >= 2)
        log(f"  {steps:8d} steps  ordered " + " ".join(f"{x:.2f}" for x in f.tolist())
            + f"   done {int(done.sum())}/{R}")
        if bool(done.all()):
            break
    return {"history": hist, "nucleation_step": nuc_step, "steps": steps}


def staircase_condense(sim: FastSim, fp: Fingerprinter, T_hi: float, T_lo: float, levels: int,
                       level_steps: int, hold_max: int, log=print):
    """Atoms: each replica walks down a temperature staircase; when its order jumps by >0.1
    it holds that temperature while the crystal grows, then continues."""
    R = sim.cfg.replicas
    Ts = torch.tensor([T_hi * (T_lo / T_hi) ** (k / (levels - 1)) for k in range(levels)])
    level = torch.zeros(R, dtype=torch.long)
    holding = torch.zeros(R, dtype=torch.bool)
    held = torch.zeros(R, dtype=torch.long)
    best = torch.zeros(R)
    stale = torch.zeros(R, dtype=torch.long)
    prev = torch.full((R,), -1.0)
    T_nuc = [None] * R
    hist = []
    while bool((level < levels).any()):
        T_now = Ts[level.clamp(max=levels - 1)]
        T_now = torch.where(level >= levels, torch.tensor(T_lo), T_now)
        sim.run(level_steps, lambda t: T_now)
        res = score_all(sim, fp)
        f = torch.tensor([r["summary"]["ordered_fraction"] for r in res])
        hist.append({"T": T_now.tolist(), "ordered": f.tolist(), "holding": holding.tolist()})
        log("  T " + " ".join(f"{x:.3f}" for x in T_now.tolist()) + "\n  f " + " ".join(f"{x:.3f}" for x in f.tolist()))
        for r in range(R):
            if level[r] >= levels:
                continue
            if holding[r]:
                held[r] += level_steps
                if f[r] > best[r] + 0.02:
                    best[r], stale[r] = f[r], 0
                else:
                    stale[r] += 1
                if stale[r] >= 2 or held[r] >= hold_max:
                    holding[r] = False
                    level[r] += 1
                continue
            if T_nuc[r] is None and prev[r] >= 0 and f[r] > prev[r] + 0.1:
                T_nuc[r] = float(T_now[r])
                holding[r], best[r], stale[r], held[r] = True, f[r], 0, 0
                continue
            prev[r] = f[r]
            level[r] += 1
    return {"history": hist, "T_nucleation": T_nuc}


def heal(sim: FastSim, fp: Fingerprinter, cycles: int, steps: int, heal_T, radius=(3.0, 8.0),
         quench_steps: int = 3000, log=print):
    """Local reheating, per replica. heal_T(t) -> (R,) temperature of the melted ball at
    progress t. A replica keeps its move only if its enthalpy (or energy) dropped."""
    R, dev = sim.cfg.replicas, sim.dev
    sim.quench(quench_steps)
    H = sim.enthalpy().cpu()
    hist = [{"cycle": 0, "H": (H / sim.cfg.n).tolist(), "accepted": None}]
    acc_total = torch.zeros(R, dtype=torch.long)
    for cyc in range(1, cycles + 1):
        hot = torch.zeros(R, sim.cfg.n, device=dev)
        for r in range(R):
            dis = fp(sim.replica(r))["disorder"]
            w = dis.clamp_min(0) ** 2
            c = int(torch.multinomial(w / w.sum(), 1).item()) if w.sum() > 0 else 0
            ds = sim.s[r] - sim.s[r, c]
            ds = ds - torch.round(ds)
            rad = radius[0] + (radius[1] - radius[0]) * torch.rand(1).item()
            hot[r] = ((ds @ sim.h[r]).norm(dim=1) < rad).float()
        old = sim.state()
        sim.run(steps, lambda t: hot * heal_T(t).to(dev)[:, None])
        sim.quench(quench_steps)
        Hn = sim.enthalpy().cpu()
        accept = Hn < H
        sim.restore(old, mask=~accept.to(dev))
        H = torch.where(accept, Hn, H)
        acc_total += accept.long()
        hist.append({"cycle": cyc, "H": (H / sim.cfg.n).tolist(), "accepted": accept.tolist()})
        log(f"  heal {cyc:3d} accepted {int(accept.sum())}/{R}  (total kept {acc_total.tolist()})")
    return hist


def finalize(sim: FastSim, P_final: float = 1e-5, steps: int = 4000):
    """Soft spheres: lower the pressure at T=0 so overlaps vanish (near hard-sphere density)."""
    P0 = sim.cfg.P
    sim.set_gamma(sim.cfg.gamma_quench)
    sim.run(steps, lambda t: 0.0, lambda t: P0 * (P_final / P0) ** t)
    sim.set_gamma(sim.cfg.gamma)
