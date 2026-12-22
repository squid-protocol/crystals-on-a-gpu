"""Animated GIFs for the blog, made from real runs of this repo's simulations.

    PYTHONPATH=. python tools/make_gifs.py glass     # 2D: cooled fast vs cooled slowly
    PYTHONPATH=. python tools/make_gifs.py landscape # toy 1D landscape: downhill only vs noise + cooling
    PYTHONPATH=. python tools/make_gifs.py e8        # 64 random 8D lattices, short vs long schedule

Output: blog/assets/*.gif. Each command prints the numbers its caption should quote.
"""
from __future__ import annotations

import argparse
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["glass", "landscape", "e8", "axes"])
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"glass": glass, "landscape": landscape, "e8": e8, "axes": axes_figure}[a.which](a)
