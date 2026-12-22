"""Large-system mode: thousands of soft spheres in one periodic box, crystallised by
cooling, then healed by local reheating.

Physics (single system, float32 on the GPU)
* Pair energy 1/2 (1-r)^2 for r < 1: points only repel.
* Brownian dynamics at temperature T: each step  dx = F dt + sqrt(2 T dt) * noise.
  Temperature can differ per point, which is how a region is "locally heated".
* Constant pressure: the box (rows of h) strains toward the target pressure P using the
  measured pressure tensor (virial). It may stretch and shear, so a crystal is not forced
  to fit a cubic box.
* The control knob is P* = P / T (reduced pressure). Low P* = fluid, high P* = solid.
  Cooling = raising P* from ~2 to ~60 at fixed P.

Healing loop (the "local reheating mutation")
1. Score every point's disorder: how far its neighbour-distance profile is from the most
   typical profile in the system (reference-free; uses no known lattice).
2. Pick a disordered point (likelier the more disordered it is), melt a ball around it,
   cool that ball slowly while the rest stays cold, then quench everything.
3. Keep the result only if the enthalpy H = U + P V went down (denser at the same
   pressure = thermodynamically better); otherwise restore the old state.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as Fnn

from .sim import ball_volume, reduce_cell


# ----------------------------------------------------------------------------- pairs
def build_pairs(s: torch.Tensor, h: torch.Tensor, rc: float, chunk: int = 1024):
    """All pairs i<j closer than rc (minimum image). Returns (i, j) index tensors."""
    N = s.shape[0]
    ar = torch.arange(N, device=s.device)
    I, J = [], []
    for a in range(0, N, chunk):
        b = min(N, a + chunk)
        ds = s[None, :, :] - s[a:b, None, :]
        ds = ds - torch.round(ds)
        r2 = ((ds @ h) ** 2).sum(-1)
        mask = (r2 < rc * rc) & (ar[None, :] > ar[a:b, None])
        ii, jj = torch.nonzero(mask, as_tuple=True)
        I.append(ii + a)
        J.append(jj)
    return torch.cat(I), torch.cat(J)


def pair_vectors(s, h, i, j):
    ds = s[j] - s[i]
    ds = ds - torch.round(ds)
    d = ds @ h
    return d, d.norm(dim=1).clamp_min(1e-9)


def forces(s, h, i, j):
    """Forces (N,D), energy U, virial tensor W = sum_pairs d (x) f_vec."""
    d, r = pair_vectors(s, h, i, j)
    f = torch.relu(1.0 - r)
    fvec = (f / r)[:, None] * d                       # force on j, pushing it away from i
    F = torch.zeros_like(s)
    F.index_add_(0, j, fvec)
    F.index_add_(0, i, -fvec)
    U = 0.5 * (f * f).sum()
    W = d.T @ fvec
    return F, U, W


LJ_SIGMA = 2 ** (-1 / 6)              # so the Lennard-Jones minimum sits at r = 1 (one diameter)


def lj_forces(s, h, i, j, cut: float, core: float = 0.8):
    """Lennard-Jones 'atoms': 4[(sig/r)^12 - (sig/r)^6], energy shifted to 0 at r = cut.
    Strong repulsion inside r=1, attraction out to cut. Force is capped below r=core so a
    random start with overlaps does not explode."""
    d, r = pair_vectors(s, h, i, j)
    inside = r < cut
    rr = r.clamp_min(core)
    sr6 = (LJ_SIGMA / rr) ** 6
    fmag = torch.where(inside, 24 * (2 * sr6 * sr6 - sr6) / rr, torch.zeros_like(r))   # >0 = repulsive
    sc6 = (LJ_SIGMA / cut) ** 6
    u = torch.where(inside, 4 * (sr6 * sr6 - sr6) - 4 * (sc6 * sc6 - sc6), torch.zeros_like(r))
    fvec = (fmag / r)[:, None] * d
    F = torch.zeros_like(s)
    F.index_add_(0, j, fvec)
    F.index_add_(0, i, -fvec)
    return F, u.sum(), d.T @ fvec


def tile(s, h, m: int):
    """m^D supercell of a small cell (used to put reference lattices through the same code)."""
    D = h.shape[0]
    grid = torch.stack(torch.meshgrid(*[torch.arange(m, dtype=s.dtype, device=s.device)] * D,
                                      indexing="ij"), -1).reshape(-1, D)
    s2 = ((s[None, :, :] + grid[:, None, :]) / m).reshape(-1, D)
    return s2, h * m


# ----------------------------------------------------------------------------- system
@dataclass
class BulkConfig:
    dim: int
    n: int = 2000
    seed: int = 0
    phi0: float = 0.3                 # packing fraction of the starting random gas
    P: float = 1e-2                   # working pressure: overlaps ~1%, near hard-sphere
    pstar_start: float = 2.0          # reduced pressure P/T at start of cooling (fluid)
    pstar_end: float = 60.0           # ... at end of cooling (deep solid)
    pstar_hold: tuple = (8.0, 25.0)   # crystals form in here (all D): spend most time here
    hold_frac: float = 0.7
    hold_pstar: float = 0.0           # >0: crystallise by holding at this P* (adaptive, see crystallize)
    hold_check: int = 50000           # steps between order checks during the hold
    hold_max: int = 1500000           # give up holding after this many steps
    anneal_steps: int = 40000
    quench_steps: int = 3000
    dt: float = 0.2
    skin: float = 0.5
    baro_gain: float = 0.05           # box strain per step per unit (Pi/P - 1)
    baro_max: float = 1e-3            # max box strain per step
    heal_cycles: int = 20
    heal_steps: int = 5000
    heal_radius: tuple = (3.0, 8.0)   # melt-ball radius drawn uniformly from this range (diameters)
    final_P: float = 1e-5             # pressure for the final (near hard-sphere) density
    final_steps: int = 4000
    log_every: int = 0
    grow_pstar: float = 0.0           # >0: once a nucleus appears, grow it gently at this lower P*
    # attractive 'atoms' mode
    potential: str = "soft"           # "soft" (repulsion + pressure) or "lj" (Lennard-Jones atoms)
    barostat: bool = True             # False = fixed box, no external pressure at all
    lj_cut: float = 2.5               # LJ cutoff, in units of sigma


class Bulk:
    def __init__(self, cfg: BulkConfig, device="cuda"):
        self.cfg, self.dev = cfg, device
        self.g = torch.Generator(device=device).manual_seed(cfg.seed)
        D, N = cfg.dim, cfg.n
        self.s = torch.rand(N, D, generator=self.g, device=device)
        L = (N * ball_volume(D, 0.5) / cfg.phi0) ** (1 / D)
        self.h = L * torch.eye(D, device=device)
        self.cut = cfg.lj_cut * LJ_SIGMA if cfg.potential == "lj" else 1.0
        self.rc = self.cut + cfg.skin
        # temperature of a locally heated ball during healing, as a function of progress t
        self.heal_T = lambda t: cfg.P / self.pstar(t)
        self._rebuild()

    # -- bookkeeping
    @property
    def volume(self) -> float:
        return torch.linalg.det(self.h).abs().item()

    @property
    def phi(self) -> float:
        return self.cfg.n * ball_volume(self.cfg.dim, 0.5) / self.volume

    def _rebuild(self):
        hs = self.h.unsqueeze(0)
        ss = self.s.unsqueeze(0)
        reduce_cell(ss, hs)                           # keep the box from shearing into a sliver
        self.s, self.h = ss[0], hs[0]
        heights = 1.0 / torch.linalg.inv(self.h).norm(dim=0)
        if heights.min().item() < 2 * self.rc:
            raise RuntimeError("box too small for minimum image; use more points")
        self.i, self.j = build_pairs(self.s, self.h, self.rc)
        self.s_ref, self.h_ref = self.s.clone(), self.h.clone()

    def state(self):
        return self.s.clone(), self.h.clone()

    def restore(self, st):
        self.s, self.h = st[0].clone(), st[1].clone()
        self._rebuild()

    # -- dynamics
    def step(self, T, P: float):
        """One Brownian step. T: float or (N,) per-point temperature. One GPU sync per step."""
        cfg, dev = self.cfg, self.dev
        eye = torch.eye(cfg.dim, device=dev)
        F, U, W = self.forces()
        noise = torch.randn(self.s.shape, generator=self.g, device=dev)
        if torch.is_tensor(T):
            noise = torch.sqrt(2 * T * cfg.dt)[:, None] * noise
            Tmean = T.mean()
        else:
            noise = math.sqrt(2 * T * cfg.dt) * noise
            Tmean = T
        dx = F * cfg.dt + noise
        self.s = torch.remainder(self.s + dx @ torch.linalg.inv(self.h), 1.0)
        if cfg.barostat:
            # strain the box toward the target pressure (symmetric strain, no rotation)
            V = torch.linalg.det(self.h).abs()
            Pi = (cfg.n * Tmean * eye + W) / V
            eps = (cfg.baro_gain * (Pi / P - eye)).clamp(-cfg.baro_max, cfg.baro_max)
            eps = 0.5 * (eps + eps.T)
            self.h = self.h @ (eye + eps)
        # neighbour list: rebuild once particles may have crossed the skin
        ds = self.s - self.s_ref
        ds = ds - torch.round(ds)
        # particle moves + how much the box strain can change any neighbour distance (<= rc * strain)
        strain = torch.linalg.matrix_norm(torch.linalg.inv(self.h_ref) @ (self.h - self.h_ref), 2)
        moved = 2 * (ds @ self.h).norm(dim=1).max() + self.rc * strain
        if moved.item() > cfg.skin:
            self._rebuild()
        return U

    def forces(self):
        if self.cfg.potential == "lj":
            return lj_forces(self.s, self.h, self.i, self.j, self.cut)
        return forces(self.s, self.h, self.i, self.j)

    def enthalpy(self, P) -> float:
        """U + P V; with a fixed box (no barostat) this is just the energy U."""
        _, U, _ = self.forces()
        return U.item() + (P * self.volume if self.cfg.barostat else 0.0)

    def run(self, steps, T_fn, P_fn, label=""):
        for k in range(steps):
            t = k / max(1, steps - 1)
            U = self.step(T_fn(t), P_fn(t))
            if self.cfg.log_every and k % self.cfg.log_every == 0:
                print(f"  {label} {k:6d} phi={self.phi:.4f} U/N={U.item() / self.cfg.n:.2e}", flush=True)

    def pstar(self, t: float) -> float:
        """Cooling schedule: fast to the crystal-forming window, slow through it, fast after."""
        c = self.cfg
        lo, hi = c.pstar_hold
        a = (1 - c.hold_frac) / 2
        geo = lambda x0, x1, u: x0 * (x1 / x0) ** u
        if t < a:
            return geo(c.pstar_start, lo, t / a)
        if t < a + c.hold_frac:
            return geo(lo, hi, (t - a) / c.hold_frac)
        return geo(hi, c.pstar_end, (t - a - c.hold_frac) / max(a, 1e-9))

    def anneal(self):
        c = self.cfg
        self.run(c.anneal_steps, lambda t: c.P / self.pstar(t), lambda t: c.P, "anneal")

    def crystallize(self, fp, log=print):
        """Compress the fluid to P* = hold_pstar and hold it there (constant temperature),
        checking order on a quenched copy every hold_check steps. Stop once the ordered
        fraction has risen above 0.5 and stopped growing, or at hold_max. Then cool to
        pstar_end. Returns the order history. Uses only the reference-free score."""
        c = self.cfg
        ps = c.hold_pstar
        self.run(20000, lambda t: c.P / (c.pstar_start * (ps / c.pstar_start) ** t), lambda t: c.P, "compress")
        hist, best, stale, steps, grown = [], 0.0, 0, 0, False
        while steps < c.hold_max:
            self.run(c.hold_check, lambda t, ps=ps: c.P / ps, lambda t: c.P, "hold")
            steps += c.hold_check
            st = self.state()
            self.quench(steps=1500)
            summ = fp(self)["summary"]
            self.restore(st)
            f = summ["ordered_fraction"]
            hist.append({"hold_steps": steps, "phi": self.phi, **summ})
            log(f"  hold {steps:8d} P*={ps:5.1f} phi={self.phi:.4f} ordered={f:.3f}")
            if c.grow_pstar and not grown and f > 0.25:
                # a nucleus has formed: drop the supersaturation so it grows slowly and cleanly
                ps, grown, stale = c.grow_pstar, True, 0
                log(f"  nucleus detected -> growing gently at P*={ps}")
                continue
            if f > best + 0.02:
                best, stale = f, 0
            else:
                stale += 1
            if best > 0.5 and stale >= 2:
                break
        self.run(20000, lambda t: c.P / (ps * (c.pstar_end / ps) ** t), lambda t: c.P, "cool")
        return hist

    def condense(self, fp, T_hi=2.0, T_lo=0.1, levels=24, level_steps=20000,
                 hold_max=600000, log=print):
        """Atoms mode: staircase cooling of an attractive gas in a fixed box.
        At each temperature level, check order on a quenched copy. When the ordered fraction
        jumps (a nucleus formed), hold that temperature while the crystal grows (stop when it
        stops growing), then cool on to T_lo. Needs no knowledge of the melting point."""
        Ts = [T_hi * (T_lo / T_hi) ** (k / (levels - 1)) for k in range(levels)]
        hist, prev, T_nuc = [], None, None

        def score():
            st = self.state()
            self.quench(steps=2000)
            summ = fp(self)["summary"]
            self.restore(st)
            return summ

        for T in Ts:
            self.run(level_steps, lambda t, T=T: T, lambda t: 0.0, "cool")
            summ = score()
            hist.append({"T": T, "phase": "cool", **summ})
            f = summ["ordered_fraction"]
            log(f"  T={T:.3f} ordered={f:.3f} shell={summ['typical_shell_count']:.0f}")
            if prev is not None and f > prev + 0.1 and T_nuc is None:
                T_nuc, best, stale, held = T, f, 0, 0
                log(f"  nucleation at T={T:.3f}: holding while the crystal grows")
                while held < hold_max and stale < 2:
                    self.run(level_steps, lambda t, T=T: T, lambda t: 0.0, "grow")
                    held += level_steps
                    summ = score()
                    hist.append({"T": T, "phase": "grow", **summ})
                    g = summ["ordered_fraction"]
                    log(f"    grow {held:7d} ordered={g:.3f}")
                    best, stale = (g, 0) if g > best + 0.02 else (best, stale + 1)
            prev = f
        self.T_nuc = T_nuc
        if T_nuc is not None:
            Tn = T_nuc
            self.heal_T = lambda t: 1.3 * Tn * (0.5 / 1.3) ** t   # melt just above, cool below
        else:
            self.heal_T = lambda t: T_hi * (T_lo / T_hi) ** t
        return hist

    def quench(self, P=None, steps=None):
        P = self.cfg.P if P is None else P
        self.run(steps or self.cfg.quench_steps, lambda t: 0.0, lambda t: P, "quench")

    def finalize(self):
        """Lower the pressure at T=0 so overlaps vanish: near hard-sphere packing."""
        c = self.cfg
        self.run(c.final_steps, lambda t: 0.0,
                 lambda t: c.P * (c.final_P / c.P) ** t, "final")

    # -- local reheating
    def heal(self, disorder_fn, log=print):
        c = self.cfg
        self.quench()
        H = self.enthalpy(c.P)
        history = [{"cycle": 0, "enthalpy_per_n": H / c.n, "accepted": None, **disorder_fn(self)["summary"]}]
        log(f"  heal start  H/N={H / c.n:.6e}  {history[0]}")
        for cyc in range(1, c.heal_cycles + 1):
            info = disorder_fn(self)
            dis = info["disorder"]
            w = dis.clamp_min(0) ** 2
            center = int(torch.multinomial(w / w.sum(), 1, generator=self.g).item()) if w.sum() > 0 else 0
            ds = self.s - self.s[center]
            ds = ds - torch.round(ds)
            lo, hi = c.heal_radius
            radius = lo + (hi - lo) * torch.rand(1, generator=self.g, device=self.dev).item()
            hot = (ds @ self.h).norm(dim=1) < radius
            old = self.state()
            hotf = hot.float()

            def T_of(t, hotf=hotf):
                # the ball melts and is cooled again; everything else stays at T=0
                return hotf * self.heal_T(t)

            self.run(c.heal_steps, T_of, lambda t: c.P, "heal")
            self.quench()
            H_new = self.enthalpy(c.P)
            accept = H_new < H
            if accept:
                H = H_new
            else:
                self.restore(old)
            rec = {"cycle": cyc, "enthalpy_per_n": H / c.n, "accepted": bool(accept),
                   "hot_points": int(hot.sum()), **disorder_fn(self)["summary"]}
            history.append(rec)
            log(f"  heal {cyc:3d} hot={rec['hot_points']:5d} {'ACCEPT' if accept else 'reject'} "
                f"H/N={H / c.n:.6e} ordered={rec['ordered_fraction']:.3f}")
        return history


# ----------------------------------------------------------------------------- order
@dataclass
class Fingerprinter:
    """Per-point radial neighbour profile, in units of the median nearest-neighbour distance."""
    rmin: float = 0.8
    rmax: float = 2.3
    bin_w: float = 0.02
    smooth_bins: float = 1.5
    shell_cut: float = 1.2            # first shell: within this x nearest-neighbour distance
    angle_bins: int = 40
    ordered_thresh: float = 0.25      # disorder below this counts as 'ordered'
    references: dict = field(default_factory=dict)   # name -> profile (for labels only)

    def profiles(self, s, h):
        i, j = build_pairs(s, h, 1.6)
        _, r = pair_vectors(s, h, i, j)
        N = s.shape[0]
        nn = torch.full((N,), float("inf"), device=s.device)
        nn.scatter_reduce_(0, i, r, "amin")
        nn.scatter_reduce_(0, j, r, "amin")
        scale = nn[torch.isfinite(nn)].median().item()
        self._last_scale = scale
        i, j = build_pairs(s, h, self.rmax * scale)
        _, r = pair_vectors(s, h, i, j)
        x = r / scale
        nb = int(round((self.rmax - self.rmin) / self.bin_w))
        b = ((x - self.rmin) / self.bin_w).floor().long()
        ok = (b >= 0) & (b < nb)
        prof = torch.zeros(N * nb, device=s.device)
        one = torch.ones(int(ok.sum()), device=s.device)
        prof.index_add_(0, i[ok] * nb + b[ok], one)
        prof.index_add_(0, j[ok] * nb + b[ok], one)
        prof = prof.view(N, nb)
        k = torch.arange(-4, 5, device=s.device, dtype=torch.float32)
        ker = torch.exp(-0.5 * (k / self.smooth_bins) ** 2)
        ker = (ker / ker.sum()).view(1, 1, -1)
        prof = Fnn.conv1d(prof[:, None], ker, padding=4)[:, 0]
        return prof, nn / scale

    def angle_profiles(self, s, h, nn_scale: float):
        """Per point: histogram of cos(angle) between every pair of its first-shell
        neighbours (within shell_cut x nearest-neighbour distance). Dimension-agnostic:
        crystals give sharp spikes (FCC/D4: -1, -1/2, 0, 1/2), glasses a smooth hump."""
        i, j = build_pairs(s, h, self.shell_cut * nn_scale)
        d, _ = pair_vectors(s, h, i, j)
        ctr = torch.cat([i, j])
        vec = torch.cat([d, -d])
        vec = vec / vec.norm(dim=1, keepdim=True)
        order = torch.argsort(ctr)
        ctr, vec = ctr[order], vec[order]
        N = s.shape[0]
        counts = torch.bincount(ctr, minlength=N)
        K = int(counts.max().item()) if counts.numel() else 1
        start = torch.cumsum(counts, 0) - counts
        slot = torch.arange(ctr.numel(), device=s.device) - start[ctr]
        V = torch.zeros(N, K, s.shape[1], device=s.device)
        M = torch.zeros(N, K, dtype=torch.bool, device=s.device)
        V[ctr, slot] = vec
        M[ctr, slot] = True
        cos = (V @ V.transpose(1, 2)).clamp(-1, 1)                  # (N,K,K)
        pm = M[:, :, None] & M[:, None, :] & ~torch.eye(K, dtype=torch.bool, device=s.device)
        nb = self.angle_bins
        b = ((cos + 1) / 2 * nb).long().clamp(0, nb - 1)
        prof = torch.zeros(N * nb, device=s.device)
        idx = (torch.arange(N, device=s.device)[:, None, None] * nb + b)[pm]
        prof.index_add_(0, idx, torch.ones(idx.numel(), device=s.device))
        prof = prof.view(N, nb) / 2                                  # each pair counted twice
        ker = torch.tensor([0.25, 0.5, 0.25], device=s.device).view(1, 1, -1)
        prof = Fnn.conv1d(prof[:, None], ker, padding=1)[:, 0]       # soften bin-edge effects
        return prof, counts

    def __call__(self, system_or_sh):
        s, h = (system_or_sh.s, system_or_sh.h) if hasattr(system_or_sh, "s") else system_or_sh
        prof, nn = self.profiles(s, h)
        nn_scale = self._last_scale
        ang, shell_n = self.angle_profiles(s, h, nn_scale)
        typical = prof.median(dim=0).values
        typ_ang = ang.median(dim=0).values
        # bounded 0..1: 0 = same bond-angle pattern as the typical point, 1 = nothing in common
        disorder = (ang - typ_ang).abs().sum(1) / (ang.abs().sum(1) + typ_ang.abs().sum()).clamp_min(1e-9)
        ordered = disorder < self.ordered_thresh
        summary = {"ordered_fraction": ordered.float().mean().item(),
                   "median_disorder": disorder.median().item(),
                   "typical_shell_count": shell_n.float().median().item()}
        if self.references:
            names = list(self.references)
            refs = torch.stack([self.references[n] for n in names]).to(ang.device)
            dref = (ang[:, None, :] - refs[None]).abs().sum(-1) / (
                ang.abs().sum(-1)[:, None] + refs.abs().sum(-1)[None])
            best = dref.argmin(1)
            for k, n in enumerate(names):   # ordered points, labelled by the closest reference
                summary[f"frac_{n}"] = ((best == k) & ordered).float().mean().item()
        return {"disorder": disorder, "profiles": prof, "typical": typical,
                "angles": ang, "typical_angles": typ_ang, "summary": summary}

    def calibrate_on_glass(self, cfg: BulkConfig, pct: float = 0.05):
        """Reference-free threshold: 'ordered' = more ordered than (1-pct) of the points of
        a fast-quenched (no time to crystallise) glass of the same dimension and size."""
        from dataclasses import replace
        g = Bulk(replace(cfg, seed=cfg.seed + 999, potential="soft", barostat=True, dt=0.2,
                         phi0=0.3, P=1e-2))
        g.quench(steps=4000)
        d = self(g)["disorder"]
        self.ordered_thresh = torch.quantile(d, pct).item()
        return self.ordered_thresh, g.phi

    def add_references(self, refs: dict, device):
        """refs: name -> (s, h) small cell with min distance 1 (from analyze.reference_lattices)."""
        for name, (s, h) in refs.items():
            s, h = s.float().to(device), h.float().to(device)
            heights = 1.0 / torch.linalg.inv(h).norm(dim=0)
            m = int(math.ceil(2.2 * self.rmax / heights.min().item()))
            st, ht = tile(s, h, m)
            # a little thermal jitter, like a quenched simulation, so bins compare like-for-like
            g = torch.Generator(device=device).manual_seed(123)
            jit = 0.02 * torch.randn(st.shape, generator=g, device=device)
            st = torch.remainder(st + jit @ torch.linalg.inv(ht), 1.0)
            self.profiles(st, ht)
            ang, _ = self.angle_profiles(st, ht, self._last_scale)
            self.references[name] = ang.median(dim=0).values
