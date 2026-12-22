"""Fast engine: many independent systems at once, with momentum, replayed as CUDA graphs.

Differences from bulk.py (same physics otherwise):
* Underdamped Langevin dynamics (BAOAB): points carry velocity, feel friction gamma and
  thermal kicks. They coast between collisions, so structure relaxes in far fewer steps
  than the overdamped (Brownian) dynamics of bulk.py.
* Fixed-capacity neighbour table (R, N, K): every array has a fixed shape, so a block of
  steps is captured once as a CUDA graph and replayed with one launch.
* R replicas (independent systems) in every array: one run = R outcomes.

Potentials: "soft" (repulsion only, with a barostat holding pressure P) or "lj"
(Lennard-Jones atoms, normally in a fixed box with no external pressure).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .bulk import LJ_SIGMA
from .sim import ball_volume, reduce_cell


@dataclass
class FastConfig:
    dim: int
    n: int = 2000
    replicas: int = 8
    seed: int = 0
    potential: str = "soft"          # "soft" | "lj"
    barostat: bool = True
    phi0: float = 0.3                # starting packing fraction (soft) / box filling (lj)
    P: float = 1e-2                  # soft: working pressure
    dt: float = 0.0                  # 0 = default (soft 0.2, lj 0.004)
    gamma: float = 0.2               # Langevin friction
    gamma_quench: float = 2.0        # friction during T=0 quench (damped minimisation)
    skin: float = 0.0                # 0 = default (soft 1.0, lj 0.6): wide, so rebuilds are rare
    block: int = 10                  # steps per CUDA-graph replay
    lj_cut: float = 2.5              # in units of sigma
    baro_gain: float = 0.05
    baro_max: float = 1e-3
    use_graph: bool = True


class FastSim:
    def __init__(self, cfg: FastConfig, device="cuda"):
        self.cfg, self.dev = cfg, device
        torch.manual_seed(cfg.seed)
        R, N, D = cfg.replicas, cfg.n, cfg.dim
        self.lj = cfg.potential == "lj"
        self.dt = cfg.dt or (0.004 if self.lj else 0.2)   # soft: 0.3 drifts, 0.2 is exact
        self.cut = cfg.lj_cut * LJ_SIGMA if self.lj else 1.0
        self.skin = cfg.skin or (0.6 if self.lj else 1.0)
        self.rc = self.cut + self.skin
        L = (N * ball_volume(D, 0.5) / cfg.phi0) ** (1 / D)
        # ---- static state (graph-captured tensors are updated in place, never rebound)
        self.s = torch.rand(R, N, D, device=device)
        self.v = torch.zeros(R, N, D, device=device)
        self.h = (L * torch.eye(D, device=device)).repeat(R, 1, 1)
        self.T = torch.zeros(R, N, 1, device=device)          # per-point temperature
        self.Ptgt = torch.full((R, 1, 1), cfg.P, device=device)
        self.c1 = torch.zeros(R, 1, 1, device=device)         # exp(-gamma dt), per replica
        self.set_gamma(cfg.gamma)
        self.F = torch.zeros(R, N, D, device=device)
        self.U = torch.zeros(R, device=device)
        self.K = 0
        self.graph = None
        self._rebuild(force_alloc=True)

    # ------------------------------------------------------------------ neighbours
    def _count_and_build(self, K):
        """All replicas at once, rows in chunks. One host sync at the end."""
        R, N, D = self.s.shape
        nbr = torch.empty(R, N, K, dtype=torch.long, device=self.dev)
        valid = torch.empty(R, N, K, dtype=torch.bool, device=self.dev)
        maxc = torch.zeros((), dtype=torch.long, device=self.dev)
        ar = torch.arange(N, device=self.dev)
        chunk = max(16, min(N, (1 << 22) // (R * N)))   # small chunks: the GPU may be shared
        for a in range(0, N, chunk):
            b = min(N, a + chunk)
            ds = self.s[:, None, :, :] - self.s[:, a:b, None, :]          # (R,c,N,D)
            ds = ds - torch.round(ds)
            d = torch.bmm(ds.reshape(R, -1, D), self.h).view_as(ds)
            r2 = (d * d).sum(-1)                                          # (R,c,N)
            r2[:, torch.arange(b - a, device=self.dev), ar[a:b]] = float("inf")
            within = r2 < self.rc ** 2                                    # (R,c,N)
            cnt = within.sum(-1)
            maxc = torch.maximum(maxc, cnt.max())
            # compact neighbours into slots 0..K-1 with a running count (no sorting)
            slot = torch.cumsum(within, -1) - 1
            keep = within & (slot < K)
            rr, cc, jj = torch.nonzero(keep, as_tuple=True)
            blk_n = ar[a:b].view(1, -1, 1).expand(R, b - a, K).clone()     # pad with self
            blk_v = torch.zeros(R, b - a, K, dtype=torch.bool, device=self.dev)
            blk_n[rr, cc, slot[rr, cc, jj]] = jj
            blk_v[rr, cc, slot[rr, cc, jj]] = True
            nbr[:, a:b] = blk_n
            valid[:, a:b] = blk_v
        return nbr, valid, int(maxc.item())

    def _rebuild(self, force_alloc=False):
        with torch.no_grad():
            reduce_cell(self.s, self.h)                          # in place
            heights = 1.0 / torch.linalg.inv(self.h).norm(dim=1)
            if heights.min().item() < 2 * self.rc:
                raise RuntimeError("box too small for minimum image; use more points")
            K = self.K or 32
            nbr, valid, maxc = self._count_and_build(K)
            if maxc > K or force_alloc:
                K = max(K, int(maxc * 1.3) + 4)
                nbr, valid, maxc = self._count_and_build(K)
            if K != self.K:                                      # shapes changed: (re)allocate
                self.K = K
                self.nbr, self.valid = nbr, valid
                self.graph = None
            else:
                self.nbr.copy_(nbr)
                self.valid.copy_(valid)
            self.s_ref = self.s.clone()
            self.h_ref = self.h.clone()
            self._forces()                                       # F consistent with new list

    # ------------------------------------------------------------------ physics
    def _pair_geometry(self):
        R, N, D = self.s.shape
        ridx = torch.arange(R, device=self.dev)[:, None, None]
        snb = self.s[ridx, self.nbr]                              # (R,N,K,D)
        ds = snb - self.s[:, :, None, :]
        ds = ds - torch.round(ds)
        # (R,N,K,D) from i to j: one batched GEMM per replica (batch R), not one per pair
        d = torch.bmm(ds.reshape(R, -1, D), self.h).view_as(ds)
        r = d.norm(dim=-1).clamp_min(1e-9)
        return d, r

    def _forces(self):
        d, r = self._pair_geometry()
        if self.lj:
            inside = self.valid & (r < self.cut)
            rr = r.clamp_min(0.8)
            sr6 = (LJ_SIGMA / rr) ** 6
            fmag = 24 * (2 * sr6 * sr6 - sr6) / rr
            sc6 = (LJ_SIGMA / self.cut) ** 6
            u = 4 * (sr6 * sr6 - sr6) - 4 * (sc6 * sc6 - sc6)
        else:
            inside = self.valid & (r < 1.0)
            fmag = 1.0 - r
            u = 0.5 * fmag * fmag
        fmag = torch.where(inside, fmag, torch.zeros_like(fmag))
        u = torch.where(inside, u, torch.zeros_like(u))
        fvec = (fmag / r)[..., None] * d                          # force on j from i
        self.F.copy_(-fvec.sum(2))                                # force on i
        self.U.copy_(0.5 * u.sum((1, 2)))
        if self.cfg.barostat:                                     # virial tensor per replica
            self.W = 0.5 * (d[..., :, None] * fvec[..., None, :]).sum((1, 2))

    def _step(self):
        dt = self.dt
        hinv = torch.linalg.inv_ex(self.h)[0]
        self.v.add_(0.5 * dt * self.F)
        self.s.add_((0.5 * dt * self.v) @ hinv)
        c1 = self.c1
        c2 = torch.sqrt((1 - c1 * c1) * self.T)
        self.v.mul_(c1).add_(c2 * torch.randn_like(self.v))
        self.s.add_((0.5 * dt * self.v) @ hinv)
        self.s.remainder_(1.0)
        self._forces()
        self.v.add_(0.5 * dt * self.F)
        if self.cfg.barostat:
            D = self.cfg.dim
            eye = torch.eye(D, device=self.dev)
            V = torch.linalg.det(self.h).abs()[:, None, None]
            kin = torch.einsum("rnd,rne->rde", self.v, self.v)
            Pi = (kin + self.W) / V
            eps = (self.cfg.baro_gain * (Pi / self.Ptgt - eye)).clamp(-self.cfg.baro_max, self.cfg.baro_max)
            eps = 0.5 * (eps + eps.transpose(1, 2))
            self.h.copy_(self.h @ (eye + eps))

    def _block(self):
        for _ in range(self.cfg.block):
            self._step()

    def _capture(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        saved = [x.clone() for x in (self.s, self.v, self.h)]
        with torch.cuda.stream(stream):
            self._block()                                         # warm-up (allocations)
        torch.cuda.current_stream().wait_stream(stream)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._block()
        for x, y in zip((self.s, self.v, self.h), saved):         # undo warm-up/capture steps
            x.copy_(y)
        self._forces()
        self.graph = g

    def advance_block(self):
        if self.cfg.use_graph:
            if self.graph is None:
                self._capture()
            self.graph.replay()
        else:
            self._block()
        # neighbour-list safety check: one sync per block
        ds = self.s - self.s_ref
        ds = ds - torch.round(ds)
        moved = 2 * (ds @ self.h).norm(dim=-1).max()
        strain = torch.linalg.matrix_norm(torch.linalg.inv(self.h_ref) @ (self.h - self.h_ref), 2).max()
        # room for the next block: the fastest point could move about vmax*dt*block (x2 for a pair),
        # plus up to a block's worth of box strain
        ahead = 2 * 1.5 * self.v.norm(dim=-1).max() * self.dt * self.cfg.block \
            + self.rc * self.cfg.baro_max * self.cfg.block * self.cfg.barostat
        if (moved + self.rc * strain + ahead).item() > self.skin:
            self._rebuild()

    # ------------------------------------------------------------------ control
    def set_gamma(self, gamma):
        self.c1.fill_(math.exp(-gamma * self.dt))

    def set_T(self, T):
        """T: float, (R,) per replica, or (R,N) per point."""
        if torch.is_tensor(T):
            T = T.to(self.dev, torch.float32)
            if T.dim() == 1:
                T = T[:, None, None].expand_as(self.T)
            elif T.dim() == 2:
                T = T[..., None]
            self.T.copy_(T)
        else:
            self.T.fill_(float(T))

    def set_P(self, P):
        if torch.is_tensor(P):
            self.Ptgt.copy_(P.to(self.dev).view(-1, 1, 1))
        else:
            self.Ptgt.fill_(float(P))

    def run(self, steps, T_fn, P_fn=None):
        """T_fn(t) / P_fn(t), t in [0,1], called once per block."""
        nb = max(1, steps // self.cfg.block)
        for k in range(nb):
            t = k / max(1, nb - 1)
            self.set_T(T_fn(t))
            if P_fn is not None:
                self.set_P(P_fn(t))
            self.advance_block()

    def quench(self, steps=3000, P=None):
        self.set_gamma(self.cfg.gamma_quench)
        self.run(steps, lambda t: 0.0, (lambda t: P) if P is not None else None)
        self.set_gamma(self.cfg.gamma)
        self.v.zero_()

    # ------------------------------------------------------------------ bookkeeping
    @property
    def volume(self):
        return torch.linalg.det(self.h).abs()

    @property
    def phi(self):
        return self.cfg.n * ball_volume(self.cfg.dim, 0.5) / self.volume

    def enthalpy(self):
        """Per replica: U + P V (soft, barostat) or just U (fixed box)."""
        self._forces()
        H = self.U.clone()
        if self.cfg.barostat:
            H += self.Ptgt.view(-1) * self.volume
        return H

    def state(self):
        return self.s.clone(), self.v.clone(), self.h.clone()

    def restore(self, st, mask=None):
        """Restore all replicas, or only those where mask (R,) is True."""
        if mask is None:
            mask = torch.ones(self.cfg.replicas, dtype=torch.bool, device=self.dev)
        m = mask.view(-1, 1, 1)
        for x, y in zip((self.s, self.v, self.h), st):
            x.copy_(torch.where(m, y, x))
        self._rebuild()

    def replica(self, r):
        return self.s[r], self.h[r]
