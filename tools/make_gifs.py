"""Animated GIFs for the blog, made from real runs of this repo's simulations.

    PYTHONPATH=. python tools/make_gifs.py glass     # 2D: cooled fast vs cooled slowly
    PYTHONPATH=. python tools/make_gifs.py landscape # toy 1D landscape: downhill only vs noise + cooling
    PYTHONPATH=. python tools/make_gifs.py e8        # 64 random 8D lattices, short vs long schedule

Output: blog/assets/*.gif. Each command prints the numbers its caption should quote.
"""
from __future__ import annotations

import argparse
import itertools
import colorsys
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

OUT = Path(__file__).resolve().parent.parent / "blog" / "assets"
BG, FG, DIM = "#0d1117", "#e6edf3", "#7d8590"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "text.color": FG,
                     "axes.labelcolor": FG, "xtick.color": DIM, "ytick.color": DIM,
                     "axes.edgecolor": "#30363d", "font.size": 11})


def write_gif(frames_dir: Path, name: str, fps: int, width: int, colours: int = 256):
    """Stitch frame_%04d.png into a GIF with a generated palette (small and clean)."""
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / name
    pal = frames_dir / "palette.png"
    src = ["-framerate", str(fps), "-i", str(frames_dir / "frame_%04d.png")]
    scale = f"scale={width}:-1:flags=lanczos"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *src, "-vf", f"{scale},palettegen=max_colors={colours}:stats_mode=diff",
                    str(pal)], check=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *src, "-i", str(pal), "-lavfi",
                    f"{scale}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
                    "-loop", "0", str(out)], check=True)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


class Frames:
    def __init__(self):
        self.dir = Path(tempfile.mkdtemp(prefix="gif_", dir=Path(__file__).resolve().parent.parent / "results"))
        self.n = 0

    def add(self, fig, repeat: int = 1):
        for _ in range(repeat):
            fig.savefig(self.dir / f"frame_{self.n:04d}.png", dpi=100, facecolor=BG)
            self.n += 1

    def done(self, name, fps, width, colours: int = 256):
        write_gif(self.dir, name, fps, width, colours)
        shutil.rmtree(self.dir)


# ----------------------------------------------------------------------------- 1. glass vs crystal (2D)
def psi6(b):
    """Six-fold bond order per point: |psi6| ~ 1 in a hexagonal crystal; its angle = grain orientation."""
    from spheres.bulk import build_pairs, pair_vectors
    i, j = build_pairs(b.s, b.h, 1.35)
    d, _ = pair_vectors(b.s, b.h, i, j)
    z = torch.exp(6j * torch.atan2(d[:, 1], d[:, 0]).to(torch.complex64))
    N = b.s.shape[0]
    acc = torch.zeros(N, dtype=torch.complex64, device=b.s.device)
    cnt = torch.zeros(N, device=b.s.device)
    acc.index_add_(0, i, z); acc.index_add_(0, j, z)
    one = torch.ones_like(i, dtype=torch.float32)
    cnt.index_add_(0, i, one); cnt.index_add_(0, j, one)
    return (acc / cnt.clamp_min(1)).cpu().numpy()


def colours(p):
    mag = np.clip(np.abs(p), 0, 1)
    hue = (np.angle(p) + math.pi) / (2 * math.pi)
    out = np.empty((len(p), 3))
    for k in range(len(p)):
        o = max(0.0, (mag[k] - 0.45) / 0.55)            # grey below ~0.45: disordered
        out[k] = colorsys.hsv_to_rgb(hue[k], 0.85 * o, 0.45 + 0.5 * o)
    return out


def draw_points(ax, b, p, title):
    ax.clear()
    x = (b.s @ b.h).cpu().numpy()
    ax.scatter(x[:, 0], x[:, 1], c=colours(p), s=9, linewidths=0)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, fontsize=12, color=FG)


def glass(args):
    from spheres.bulk import Bulk, BulkConfig
    nfr = 60
    runs = {"fast": 1500, "slow": 40000}
    sims = {k: Bulk(BulkConfig(dim=2, n=args.n, seed=args.seed, anneal_steps=v)) for k, v in runs.items()}
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.4))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.08, wspace=0.05)
    fr = Frames()
    done = {k: 0 for k in runs}
    for f in range(nfr + 1):
        for k, b in sims.items():
            target = round(runs[k] * f / nfr)
            c = b.cfg
            while done[k] < target:
                t = done[k] / max(1, runs[k] - 1)
                b.step(c.P / b.pstar(t), c.P)
                done[k] += 1
        stats = {}
        fig.texts.clear()
        for ax, (k, b) in zip(axes, sims.items()):
            p = psi6(b)
            stats[k] = (np.abs(p) > 0.7).mean()
            lab = "Cooled fast" if k == "fast" else "Cooled slowly"
            draw_points(ax, b, p, f"{lab}: {done[k]:,} steps")
        fig.text(0.5, 0.95, f"Same {args.n:,} random disks, two cooling speeds   ({100 * f // nfr}% of the cooling)",
                 ha="center", fontsize=13, color=FG)
        fig.text(0.5, 0.025, "color = which way the local crystal points    gray = disordered",
                 ha="center", color=DIM, fontsize=10)
        fr.add(fig, repeat=12 if f == nfr else 1)
        print(f"frame {f}/{nfr}  ordered(|psi6|>0.7): fast {stats['fast']:.2f} slow {stats['slow']:.2f}", flush=True)
    fr.done("glass-vs-crystal-2d.gif", fps=10, width=600, colours=64)


# ----------------------------------------------------------------------------- 2. toy landscape
def landscape(args):
    f = lambda x: 0.1 * (x - 2.0) ** 2 + 0.55 * np.sin(2.6 * x) + 0.25 * np.sin(6.3 * x + 1)
    df = lambda x: 0.2 * (x - 2.0) + 1.43 * np.cos(2.6 * x) + 1.575 * np.cos(6.3 * x + 1)
    rng = np.random.default_rng(args.seed)
    W, steps, nfr, dt, T0 = 40, 30000, 90, 0.01, 1.0
    x0 = rng.uniform(-9, 9, W)
    xa, xb = x0.copy(), x0.copy()
    grid = np.linspace(-10, 12, 800)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6), sharey=True)
    fig.subplots_adjust(left=0.03, right=0.98, top=0.82, bottom=0.12, wspace=0.05)
    fr = Frames()
    xg = grid[np.argmin(f(grid))]
    for k in range(nfr + 1):
        lo, hi = (k - 1) * steps // nfr if k else 0, k * steps // nfr
        for st in range(lo, hi):
            T = T0 * (1 - st / steps) ** 2
            xa = np.clip(xa - dt * df(xa), -10, 12)
            xb = np.clip(xb - dt * df(xb) + math.sqrt(2 * T * dt) * rng.standard_normal(W), -10, 12)
        T = T0 * (1 - hi / steps) ** 2
        for ax, xs, title in ((axes[0], xa, "Downhill only"),
                              (axes[1], xb, f"Downhill + noise, cooling   T = {T:.2f}")):
            ax.clear()
            ax.plot(grid, f(grid), color="#58a6ff", lw=2)
            ax.scatter(xs, f(xs) + 0.12, s=36, color="#f0b429", edgecolors=BG, linewidths=0.6, zorder=3)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(title, fontsize=12, color=FG)
            ax.annotate("deepest valley", (xg, f(xg) - 0.05), (xg, f(xg) - 1.0), ha="center", color=DIM,
                        fontsize=9, arrowprops=dict(arrowstyle="->", color=DIM))
        near = lambda xs: (np.abs(xs - xg) < 0.6).mean()
        fig.suptitle(f"40 searchers on a bumpy landscape   in the deepest valley: "
                     f"{int(near(xa) * W)} vs {int(near(xb) * W)}", fontsize=13, color=FG)
        fr.add(fig, repeat=15 if k == nfr else 1)
    print(f"deepest valley at x={xg:.2f}: downhill-only {int(near(xa) * W)}/{W}, annealed {int(near(xb) * W)}/{W}")
    fr.done("landscape-noise-cooling.gif", fps=12, width=720)


# ----------------------------------------------------------------------------- 3. E8 race
def e8(args):
    from spheres.highd import HighDConfig, analyse, relax_lattices
    from spheres.sim import ball_volume
    E8 = 0.25367
    V = ball_volume(8, 0.5)
    tracks, finals = {}, {}
    for steps in (4000, 20000):
        rec = []

        def cb(step, r, h, rec=rec):
            rmin = r.min(dim=1).values                     # shortest listed vector of each lattice
            det = torch.linalg.det(h).abs()
            rec.append((V * rmin ** 8 / det).cpu().numpy())

        h = relax_lattices(HighDConfig(dim=8, trials=64, steps=steps, seed=args.seed), on_step=cb,
                           every=max(1, steps // 400))
        raw = np.array(rec)                                # (~400, 64), noisy while the run is hot
        pad = np.pad(raw, ((7, 7), (0, 0)), mode="edge")
        sm = np.median(np.lib.stride_tricks.sliding_window_view(pad, 15, axis=0), axis=-1)
        tracks[steps] = sm[np.linspace(0, len(sm) - 1, 100).round().astype(int)]
        out, _ = analyse(h)
        finals[steps] = sum(1 for o in out if o["name"] == "E8")
        print(f"{steps} steps: identified E8 in {finals[steps]}/64 after the final settle", flush=True)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.0), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.83, bottom=0.12, wspace=0.06)
    fr = Frames()
    n = 100
    xs = np.linspace(0, 100, n)
    for k in range(1, n + 1):
        last = k == n
        for ax, (steps, tr) in zip(axes, tracks.items()):
            ax.clear()
            for t in range(64):
                y = np.minimum(tr[:k, t], 0.27)
                hit = y[-1] > 0.25
                ax.plot(xs[:k], y, color="#f0b429" if hit else "#58a6ff", lw=1.2 if hit else 0.8,
                        alpha=0.95 if hit else 0.4)
            ax.axhline(E8, color="#f85149", ls="--", lw=1.2)
            ax.text(2, E8 + 0.004, "E8", color="#f85149", fontsize=11)
            ax.set_xlim(0, 100); ax.set_ylim(0, 0.28)
            hits = finals[steps] if last else int((tr[k - 1] > 0.25).sum())
            ax.set_title(f"{steps:,} steps per run   reached E8: {hits}/64", fontsize=12, color=FG)
            ax.set_xlabel("% of the cooling schedule", color=DIM)
        axes[0].set_ylabel("packing density", color=DIM)
        fig.suptitle("64 random 8-dimensional lattices, same starting points", fontsize=13, color=FG)
        fr.add(fig, repeat=18 if last else 1)
    fr.done("e8-short-vs-long.gif", fps=12, width=720)


# ----------------------------------------------------------------------------- 4. same curve, two labels (static)
def axes_figure(args):
    """One landscape drawn twice: an energy diagram for chemists, a loss landscape for machine learning."""
    x = np.linspace(0, 10, 600)
    y = (2.6 - 1.2 * np.exp(-((x - 2.4) / 0.9) ** 2)
         - 2.0 * np.exp(-((x - 7.2) / 1.1) ** 2) + 0.9 * np.exp(-((x - 4.8) / 0.8) ** 2) + 0.012 * (x - 5) ** 2)
    i1 = np.argmin(np.where(x < 4, y, 9)); i2 = np.argmin(np.where(x > 5.5, y, 9))
    ih = np.argmax(np.where((x > 3) & (x < 6.5), y, -9))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.14, wspace=0.08)
    labels = [("Chemistry", "Energy", "Arrangement of the atoms", "shallow valley", "deeper valley",
               "activation\nenergy"),
              ("Machine learning", "Error (\"loss\")", "The model's adjustable settings", "a so-so model",
               "a better model", "barrier")]
    for ax, (head, ylab, xlab, v1, v2, hill) in zip(axes, labels):
        ax.plot(x, y, color="#58a6ff", lw=2.5)
        ax.set_title(head, fontsize=13, color=FG)
        ax.set_ylabel(ylab, color=FG, fontsize=12); ax.set_xlabel(xlab, color=FG, fontsize=12)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for i, lab in ((i1, v1), (i2, v2)):
            ax.scatter([x[i]], [y[i] + 0.09], s=70, color="#f0b429", edgecolors=BG, zorder=3)
            ax.text(x[i], y[i] - 0.28, lab, ha="center", va="top", color=FG, fontsize=11)
        ax.annotate("", (x[ih], y[ih]), (x[ih], y[i1]), arrowprops=dict(arrowstyle="<->", color="#f85149", lw=1.5))
        ax.plot([x[i1], x[ih]], [y[i1], y[i1]], color="#f85149", lw=1, ls=":")
        ax.text(x[ih] + 0.15, (y[ih] + y[i1]) / 2, hill, color="#f85149", fontsize=11, va="center",
                bbox=dict(boxstyle="round,pad=0.2", facecolor=BG, edgecolor="none"), zorder=4)
        ax.set_ylim(min(y) - 0.75, max(y) + 0.3)
    fig.suptitle("The same picture, two labels", fontsize=14, color=FG)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "energy-vs-loss.png"
    fig.savefig(out, dpi=150, facecolor=BG)
    print(f"wrote {out} ({out.stat().st_size / 1e3:.0f} kB)")


# ----------------------------------------------------------------------------- 5. distance fingerprint (static)
def fingerprint(args):
    """Neighbor distances seen by each dot: a random cloud (smear) vs the program's best 3D result (spikes)."""
    from spheres.analyze import density, neighbour_distances
    from spheres.sim import RelaxConfig, relax
    g = torch.Generator().manual_seed(args.seed)
    # random cloud: 2,000 uniform points in a periodic unit cube, distances in units of the mean nearest distance
    x = torch.rand(2000, 3, generator=g, dtype=torch.float64)
    d = x[:, None, :] - x[None, :, :]
    d = d - torch.round(d)
    r = d.norm(dim=-1) + torch.eye(2000, dtype=torch.float64) * 9
    r = r / r.min(dim=1).values.mean()
    rand = r[r < 2.5].numpy()
    # crystal: best of 64 small-cell runs (4 dots per cell)
    s, h = relax(RelaxConfig(dim=3, n_points=4, trials=64, seed=args.seed))
    dens = torch.tensor([density(s[b], h[b]) for b in range(s.shape[0])])
    b = int(dens.argmax())
    _, rows = neighbour_distances(s[b], h[b], rcut=2.5)
    cryst = np.concatenate([np.asarray(rr) for rr in rows])
    npts = len(rows)
    bins = np.linspace(0, 2.5, 251)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=False)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.83, bottom=0.15, wspace=0.18)
    hr, _ = np.histogram(rand, bins); hc, _ = np.histogram(cryst, bins)
    for ax, hh, n, title, col in ((axes[0], hr, 2000, "A random cloud", "#7d8590"),
                                  (axes[1], hc, npts, f"After relaxing (density {float(dens[b]):.4f})", "#58a6ff")):
        ax.bar(bins[:-1], hh / n, width=bins[1] - bins[0], align="edge", color=col)
        ax.set_title(title, fontsize=13, color=FG)
        ax.set_xlabel("distance to a neighbor (1 = nearest)", color=FG, fontsize=11)
        ax.set_xlim(0, 2.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("neighbors per dot", color=FG, fontsize=11)
    from matplotlib.ticker import MaxNLocator
    axes[1].yaxis.set_major_locator(MaxNLocator(integer=True))
    shells = []                                            # label each spike with its measured count
    for k in np.nonzero(hc)[0]:
        if shells and k - shells[-1][1] <= 2:
            shells[-1] = (shells[-1][0] + hc[k], k, shells[-1][2])
        else:
            shells.append((hc[k], k, k))
    for cnt, k1, k0 in shells:
        n = cnt / npts
        if n >= 1:
            axes[1].text(bins[(k0 + k1) // 2], n + 0.3, f"{n:.0f}", ha="center", color=FG, fontsize=11)
    print("shells:", [(round(float(bins[k0]), 3), round(c / npts, 2)) for c, k1, k0 in shells])
    fig.suptitle("What each dot sees around it, in 3D", fontsize=14, color=FG)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "fingerprint-random-vs-crystal.png"
    fig.savefig(out, dpi=150, facecolor=BG)
    print(f"wrote {out}; crystal best density {float(dens[b]):.5f} (FCC 0.74048), {npts} dots per cell")


# ----------------------------------------------------------------------------- 6-7. lattice illustrations (no simulation)
def _greedy_match(start, target):
    """Pair each start point with a distinct target, nearest pairs first (good enough for a picture)."""
    d = ((start[:, None, :] - target[None, :, :]) ** 2).sum(-1)
    order = np.dstack(np.unravel_index(np.argsort(d, axis=None), d.shape))[0]
    used_s, used_t, perm = set(), set(), np.zeros(len(start), int)
    for i, j in order:
        if i not in used_s and j not in used_t:
            used_s.add(i); used_t.add(j); perm[i] = j
            if len(used_s) == len(start):
                break
    return target[perm]


def _ease(t):
    return t * t * (3 - 2 * t)


def _hex_patch(nx, ny):
    a1, a2 = np.array([1.0, 0.0]), np.array([0.5, 3 ** 0.5 / 2])
    pts = np.array([i * a1 + j * a2 for j in range(ny) for i in range(-(j // 2), nx - (j // 2))])
    return pts - pts.mean(0), a1, a2


def ordering(args):
    """2D: random dots -> hexagonal field; one dot's neighbor distances and a histogram, then a repeating tile."""
    rng = np.random.default_rng(args.seed)
    target, a1, a2 = _hex_patch(11, 11)
    lo, hi = target.min(0), target.max(0)
    start = rng.uniform(lo, hi, size=target.shape)
    target = _greedy_match(start, target)
    centre = int(np.argmin((target ** 2).sum(1)))
    inner = np.nonzero((np.abs(target) < [3.2, 2.9]).all(1))[0]          # dots far from the edge
    bins = np.linspace(0, 2.6, 40)
    fig, (ax, axh) = plt.subplots(1, 2, figsize=(10, 4.8), gridspec_kw=dict(width_ratios=[1.15, 1]))
    fig.subplots_adjust(left=0.02, right=0.97, top=0.86, bottom=0.14, wspace=0.12)
    fr = Frames()
    steps = 60
    jitter = rng.normal(size=(steps + 1,) + target.shape)

    def draw(p, title, tile=None, copies=()):
        ax.clear(); axh.clear()
        ax.set_aspect("equal"); ax.axis("off")
        ax.set_xlim(lo[0] - 0.4, hi[0] + 0.4); ax.set_ylim(lo[1] - 0.4, hi[1] + 0.4)
        c = p[centre]
        r = np.linalg.norm(p - c, axis=1)
        for k in np.nonzero((r > 0) & (r < 2.05))[0]:
            ax.plot([c[0], p[k, 0]], [c[1], p[k, 1]], color="#58a6ff", lw=1, alpha=0.55, zorder=1)
        ax.scatter(p[:, 0], p[:, 1], s=55, color="#c9d1d9", edgecolors=BG, zorder=2)
        ax.scatter([c[0]], [c[1]], s=90, color="#f0b429", edgecolors=BG, zorder=3)
        for off in copies:
            q = np.array([[0, 0], a1, a1 + a2, a2, [0, 0]]) + off
            ax.plot(q[:, 0], q[:, 1], color="#3fb950", lw=1.2, alpha=0.6, zorder=2)
        if tile is not None:
            q = np.array([[0, 0], a1, a1 + a2, a2, [0, 0]]) + tile
            ax.fill(q[:, 0], q[:, 1], color="#3fb950", alpha=0.35, zorder=1)
            ax.plot(q[:, 0], q[:, 1], color="#3fb950", lw=2.2, zorder=4)
        # histogram of neighbor distances, every inner dot, in units of the typical nearest distance
        d = np.linalg.norm(p[inner][:, None, :] - p[None, :, :], axis=-1)
        d[d == 0] = np.inf
        d = d / np.median(d.min(1))
        h, _ = np.histogram(d[d < 2.6], bins)
        hh = h / len(inner)
        axh.bar(bins[:-1], hh, width=(bins[1] - bins[0]) * 0.9, align="edge", color="#58a6ff")
        axh.set_xlim(0, 2.6); axh.set_ylim(0, 7.2)
        if hh.max() < 2:
            axh.text(1.3, 2.2, "spread thin across every distance", ha="center", color=DIM, fontsize=11)
        elif hh.max() > 5.5:
            for k in np.nonzero(hh > 3)[0]:
                axh.text(bins[k] + (bins[1] - bins[0]) / 2, hh[k] + 0.15, f"{hh[k]:.0f}", ha="center", color=FG, fontsize=11)
        axh.set_xlabel("distance to a neighbor (1 = nearest)", fontsize=11)
        axh.set_ylabel("neighbors per dot", fontsize=11)
        axh.set_title("What each dot sees", fontsize=12, color=FG)
        for sp in ("top", "right"):
            axh.spines[sp].set_visible(False)
        fig.suptitle(title, fontsize=14, color=FG)

    draw(start, "Random dots: every dot sees something different"); fr.add(fig, 18)
    for s in range(1, steps + 1):
        t = _ease(s / steps)
        p = start + (target - start) * t + jitter[s] * 0.12 * (1 - t)
        draw(p, "Jiggling into place" if s < steps else "Ordered: every dot sees the same thing")
        fr.add(fig)
    fr.add(fig, 16)
    base = target[centre] - 0.0
    offs = [base + i * a1 + j * a2 for j in range(-2, 3) for i in range(-3, 3)]
    offs.sort(key=lambda o: np.linalg.norm(o - base))
    draw(target, "One tile, repeated, makes the whole pattern", tile=base); fr.add(fig, 12)
    for k in range(1, len(offs) + 1, 2):
        draw(target, "One tile, repeated, makes the whole pattern", tile=base, copies=offs[:k]); fr.add(fig)
    fr.add(fig, 30)
    fr.done("random-to-lattice.gif", fps=12, width=900, colours=64)


def lattices_123(args):
    """1D, 2D and 3D lattices forming from random dots (an illustration, not a simulation)."""
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    rng = np.random.default_rng(args.seed)
    t1 = np.stack([np.arange(12) - 5.5, np.zeros(12)], 1)
    s1 = np.stack([np.sort(rng.uniform(-5.5, 5.5, 12)), np.zeros(12)], 1)
    t2, a1, a2 = _hex_patch(7, 7)
    s2 = rng.uniform(t2.min(0), t2.max(0), size=t2.shape); t2 = _greedy_match(s2, t2)
    fcc = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    t3 = np.array([b + [i, j, k] for i in range(2) for j in range(2) for k in range(2) for b in fcc]
                  + [[x, y, z] for x in (0, 1, 2) for y in (0, 1, 2) for z in (0, 1, 2) if 2 in (x, y, z)]
                  + [[x, y, z] for x in (0.5, 1.5) for y in (0.5, 1.5) for z in (0, 2) ]
                  + [[x, y, z] for x in (0.5, 1.5) for z in (0.5, 1.5) for y in (2,)]
                  + [[x, y, z] for y in (0.5, 1.5) for z in (0.5, 1.5) for x in (2,)], float)
    t3 = np.unique(np.round(t3, 3), axis=0) - 1.0
    s3 = rng.uniform(-1, 1, size=t3.shape); t3 = _greedy_match(s3, t3)
    fig = plt.figure(figsize=(12, 4.4))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.80, bottom=0.02, wspace=0.05)
    ax1 = fig.add_subplot(1, 3, 1); ax2 = fig.add_subplot(1, 3, 2); ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    fr = Frames(); steps = 70
    j1, j2, j3 = (rng.normal(size=(steps + 1,) + s.shape) for s in (s1, s2, s3))
    j1[..., 1] = 0

    def draw(p1, p2, p3, angle, title, cells=False, grid=False):
        for tx in list(fig.texts):
            tx.remove()
        for a in (ax1, ax2):
            a.clear(); a.set_aspect("equal"); a.axis("off")
        ax3.clear(); ax3.set_axis_off()
        ax1.set_xlim(-6.3, 6.3); ax1.set_ylim(-3, 3)
        ax1.axhline(0, color="#30363d", lw=1, zorder=0)
        ax1.scatter(p1[:, 0], p1[:, 1], s=70, color="#c9d1d9", edgecolors=BG, zorder=2)
        ax2.set_xlim(t2[:, 0].min() - 0.6, t2[:, 0].max() + 0.6); ax2.set_ylim(t2[:, 1].min() - 0.6, t2[:, 1].max() + 0.6)
        ax2.scatter(p2[:, 0], p2[:, 1], s=60, color="#c9d1d9", edgecolors=BG, zorder=2)
        ax3.scatter(p3[:, 0], p3[:, 1], p3[:, 2], s=55, color="#c9d1d9", edgecolors=BG, depthshade=True)
        ax3.set_xlim(-1.1, 1.1); ax3.set_ylim(-1.1, 1.1); ax3.set_zlim(-1.1, 1.1)
        ax3.view_init(elev=18, azim=angle); ax3.set_box_aspect((1, 1, 1)); ax3.set_proj_type("ortho")
        if grid:
            for u in (-1, 0, 1):
                for v in (-1, 0, 1):
                    for line in (([-1, 1], [u, u], [v, v]), ([u, u], [-1, 1], [v, v]), ([u, u], [v, v], [-1, 1])):
                        ax3.plot(*line, color="#30363d", lw=1)
        if cells:
            g = "#3fb950"
            ax1.plot([-0.5, 0.5], [0, 0], color=g, lw=4, zorder=1)
            c = t2[np.argmin((t2 ** 2).sum(1))]
            q = np.array([[0, 0], a1, a1 + a2, a2, [0, 0]]) + c
            ax2.fill(q[:, 0], q[:, 1], color=g, alpha=0.35); ax2.plot(q[:, 0], q[:, 1], color=g, lw=2)
            for e0 in itertools.product((-1, 0), repeat=3):
                for ax_i in range(3):
                    if e0[ax_i] == -1:
                        e1 = list(e0); e1[ax_i] = 0
                        ax3.plot(*zip(e0, e1), color=g, lw=2)
        for x, name in ((0.17, "1D: a row"), (0.5, "2D: a sheet"), (0.83, "3D: a solid")):
            fig.text(x, 0.82, name, ha="center", fontsize=13, color=FG)
        fig.suptitle(title, fontsize=14, color=FG)

    draw(s1, s2, s3, 30, "Random dots"); fr.add(fig, 12)
    for s in range(1, steps + 1):
        t = _ease(s / steps); n = 0.15 * (1 - t)
        draw(s1 + (t1 - s1) * t + j1[s] * n, s2 + (t2 - s2) * t + j2[s] * n, s3 + (t3 - s3) * t + j3[s] * n * 0.5,
             30 + s, "Settling into lattices" if s < steps else "Lattices: the same spacing everywhere")
        fr.add(fig)
    for s in range(30):
        draw(t1, t2, t3, 100 + 2 * s, "Lattices: the same spacing everywhere", grid=True); fr.add(fig)
    for s in range(45):
        draw(t1, t2, t3, 160 + 2 * s, "Each one is a single tile, repeated", cells=True, grid=True); fr.add(fig)
    fr.done("lattices-1d-2d-3d.gif", fps=12, width=960, colours=64)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["glass", "landscape", "e8", "axes", "fingerprint", "ordering", "lattices"])
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"glass": glass, "landscape": landscape, "e8": e8, "axes": axes_figure, "fingerprint": fingerprint, "ordering": ordering, "lattices": lattices_123}[a.which](a)
