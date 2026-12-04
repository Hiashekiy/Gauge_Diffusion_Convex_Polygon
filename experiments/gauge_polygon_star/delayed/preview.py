"""Observation figures for the *predictions* along the reverse process.

Nothing is trained here; the figures exist so a human can watch what the network
predicts at the key steps of one sampling run:

    predictions_grid.png          rows = samples, columns = key DDIM steps
                                  (raw Z0_hat, noisy Z_t, frozen P, decoded output)
    predictions_zoom_<k>.png      the same sequence enlarged around P
    predictions_trajectory_<k>.png  every raw prediction of the run, ghosted
    predictions_steps.gif         animation of the raw prediction for one sample

The polygon is drawn only from the trigger step on: before it no polygon exists and
both conditions are Null tokens.  The decoder output appears in the last column
only -- nothing is mapped inside the loop.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from ..diffusion.gaussian_diffusion import GaussianDiffusion
from ..utils import EXPERIMENT_ROOT
from .evaluate import load_delayed_checkpoint
from .halfspace_ops import halfspace_gauge
from .sampling import PHASE_LABELS
from .visualize import (
    COL_DEC,
    COL_NOISE,
    COL_POLY,
    COL_RAW,
    COL_TRIGGER,
    _calibration_values,
    _close,
    capture,
)

OUTPUT_ROOT = EXPERIMENT_ROOT / "outputs" / "delayed_polygon_gauge_diffusion"
CANVAS = 128.0


def _key_steps(rp, n_cols: int = 6) -> list[int]:
    """Spread the sampled steps over the run, always including the trigger."""
    t, last = rp.trig, rp.n_steps - 1
    picks = {0, max(0, t - 1), t, min(last, t + 2), min(last, (t + last) // 2), max(0, last - 1), last}
    ordered = sorted(picks)
    if len(ordered) > n_cols:  # keep the trigger and the ends, drop from the middle
        keep = [0, t, last]
        for s in ordered:
            if len(keep) < n_cols and s not in keep:
                keep.append(s)
        ordered = sorted(keep)
    return ordered


def _bbox(batch, k: int, margin_frac: float = 0.18):
    """View box around the polygon plus every prediction of that sample."""
    pts = [batch.polygons.vertices[k], batch.x0_history[k].reshape(-1, 2)]
    if np.isfinite(batch.x_final[k]).all():
        pts.append(batch.x_final[k])
    allp = np.concatenate([p for p in pts if np.size(p)], axis=0)
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    span = float(np.max(hi - lo)) or 1.0
    pad = margin_frac * span + 2.0
    cx, cy = 0.5 * (lo + hi)
    half = 0.5 * span + pad
    return (cx - half, cx + half, cy - half, cy + half)


def _star(ax, v, colour, label, ls="-", alpha=1.0, ms=2.4, lw=1.0):
    closed = _close(v)
    ax.plot(closed[:, 0], closed[:, 1], ls, color=colour, lw=lw, alpha=alpha,
            marker="o", ms=ms, label=label)


def figure_grid(rp, scaler, picks: list[int], steps: list[int], path: Path,
                with_decoded: bool = True) -> None:
    b = rp.batch
    n_rows = len(picks)
    n_cols = len(steps) + (1 if with_decoded else 0)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.35 * n_cols, 2.5 * n_rows),
                             squeeze=False)
    for row, k in enumerate(picks):
        box = _bbox(b, k)
        for col, step in enumerate(steps):
            ax = axes[row, col]
            has_poly = b.phases[k, step] >= 1
            if has_poly:
                ax.plot(_close(b.polygons.vertices[k])[:, 0], _close(b.polygons.vertices[k])[:, 1],
                        "-", color=COL_POLY, lw=1.5)
                ax.fill(_close(b.polygons.vertices[k])[:, 0], _close(b.polygons.vertices[k])[:, 1],
                        color=COL_POLY, alpha=0.05)
                ax.scatter(*b.polygons.hs.center[k], marker="+", s=40, color="tab:green")
            x_t = scaler.denorm(rp.states[k, step].reshape(10, 2))
            ax.scatter(x_t[:, 0], x_t[:, 1], s=4, color=COL_NOISE, zorder=1)
            _star(ax, b.x0_history[k, step], COL_RAW, "raw Z0_hat", lw=1.0)
            phase = PHASE_LABELS[int(b.phases[k, step])]
            g = b.raw_gauge[k, step]
            note = f"g_raw={g:.2f}" if np.isfinite(g) else "no polygon yet"
            ax.set_title(f"step {step}  t={int(b.timesteps[step])}  [{phase}]\n{note}",
                         fontsize=6.5, color=COL_TRIGGER if step == rp.trig else "black")
            ax.set_xlim(box[0], box[1])
            ax.set_ylim(box[2], box[3])
            ax.set_aspect("equal")
            ax.tick_params(labelsize=4, labelbottom=False, labelleft=False)
            if row == 0 and col == 0:
                ax.legend(fontsize=5, loc="upper left", frameon=False)
        if with_decoded:
            ax = axes[row, n_cols - 1]
            verts = b.polygons.vertices[k]
            ax.plot(_close(verts)[:, 0], _close(verts)[:, 1], "-", color=COL_POLY, lw=1.5)
            ax.fill(_close(verts)[:, 0], _close(verts)[:, 1], color=COL_POLY, alpha=0.05)
            _star(ax, b.x0_history[k, steps[-1]], COL_RAW, "raw (reference)", ls=":", alpha=0.55, ms=0)
            _star(ax, b.x_final[k], COL_DEC, "OUTPUT = D_P(raw)", lw=1.4, ms=3.0)
            g = b.decoded_gauge[k]
            v = b.decoded_violation[k]
            ax.set_title(f"DECODED (λ=1, once)\ng_out={g:.2f}, violation={v:.2f} px",
                         fontsize=6.5, color="darkgreen")
            ax.set_xlim(box[0], box[1])
            ax.set_ylim(box[2], box[3])
            ax.set_aspect("equal")
            ax.tick_params(labelsize=4, labelbottom=False, labelleft=False)
            if row == 0:
                ax.legend(fontsize=5, loc="upper left", frameon=False)
        axes[row, 0].set_ylabel(
            f"sample {k}\nlam_m={b.lambda_m[k]:.2f}, "
            f"G_m={b.gauge_max_m[k]:.2f}\n"
            f"{int(b.polygons.n_faces[k])} faces, frozen P",
            fontsize=6.5,
        )
    fig.suptitle(
        "Raw clean prediction Z0_hat of the network along one sampling run "
        f"(trigger at DDIM step {rp.trig}).  Grey = noisy latent Z_t, black = frozen P, "
        "orange = raw Z0_hat (allowed outside P),\nblue (last column) = the single Gauge "
        "decode D_P(Z0_hat) which is strictly inside P.  Nothing is mapped inside the loop.",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def figure_zoom(rp, scaler, k: int, steps: list[int], path: Path) -> None:
    b = rp.batch
    box = _bbox(b, k, margin_frac=0.10)
    fig, axes = plt.subplots(1, len(steps), figsize=(3.0 * len(steps), 3.6))
    axes = np.atleast_1d(axes)
    verts = b.polygons.vertices[k]
    for ax, step in zip(axes, steps):
        # the polygon only exists from the trigger step on: before it both
        # conditions are Null tokens, so drawing P there would be a lie
        if b.phases[k, step] >= 1:
            ax.plot(_close(verts)[:, 0], _close(verts)[:, 1], "-", color=COL_POLY, lw=1.6)
            ax.fill(_close(verts)[:, 0], _close(verts)[:, 1], color=COL_POLY, alpha=0.05)
            ax.scatter(*b.polygons.hs.center[k], marker="+", s=60, color="tab:green",
                       label="reference c")
        x_t = scaler.denorm(rp.states[k, step].reshape(10, 2))
        ax.scatter(x_t[:, 0], x_t[:, 1], s=10, color=COL_NOISE, label="noisy Z_t")
        _star(ax, b.x0_history[k, step], COL_RAW, "raw Z0_hat", lw=1.2, ms=3.2)
        if step == rp.n_steps - 1 and np.isfinite(b.x_final[k]).all():
            _star(ax, b.x_final[k], COL_DEC, "decoded D_P(Z0_hat)", lw=1.4, ms=3.2)
        g = b.raw_gauge[k, step]
        ax.set_title(f"step {step}  t={int(b.timesteps[step])}  [{PHASE_LABELS[int(b.phases[k, step])]}]\n"
                     f"{'g_raw=%.2f' % g if np.isfinite(g) else 'no polygon yet'}",
                     fontsize=8)
        ax.set_xlim(box[0], box[1])
        ax.set_ylim(box[2], box[3])
        ax.set_aspect("equal")
        ax.tick_params(labelsize=6)
    axes[0].legend(fontsize=6, loc="upper left", frameon=False)
    fig.suptitle(f"sample {k}: key steps enlarged around the frozen polygon "
                 f"(lambda_m={b.lambda_m[k]:.2f}, "
                 f"|P|={len(verts)} vertices)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def figure_trajectory(rp, k: int, path: Path) -> None:
    """Every raw prediction of the run, ghosted, with the polygon and the output."""
    b = rp.batch
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    ax = axes[0]
    verts = b.polygons.vertices[k]
    ax.plot(_close(verts)[:, 0], _close(verts)[:, 1], "-", color=COL_POLY, lw=1.8, label="frozen P")
    ax.fill(_close(verts)[:, 0], _close(verts)[:, 1], color=COL_POLY, alpha=0.05)
    n = rp.n_steps
    for i in range(n):
        alpha = 0.06 + 0.6 * (i / max(n - 1, 1))
        _star(ax, b.x0_history[k, i], COL_RAW, None, lw=0.7, alpha=alpha, ms=0)
    _star(ax, b.x0_history[k, -1], COL_RAW, "final raw Z0_hat", lw=1.4, ms=2.6)
    _star(ax, b.x_final[k], COL_DEC, "decoded output", lw=1.6, ms=2.6)
    _star(ax, b.x0_history[k, rp.trig], COL_TRIGGER, "prediction at trigger (built P)", lw=1.1, ms=0)
    ax.set_xlim(0, CANVAS)
    ax.set_ylim(0, CANVAS)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=6, loc="upper right", frameon=False)
    ax.set_title(f"sample {k}: all {n} raw predictions (faded = early)", fontsize=8.5)

    ax = axes[1]
    steps = np.arange(n)
    ax.plot(steps, b.raw_gauge[k], color=COL_RAW, label="max Gauge of raw Z0_hat")
    ax.axhline(1.0, color="r", lw=0.9, ls=":", label="P boundary")
    ax.axhline(b.decoded_gauge[k], color=COL_DEC, lw=1.5, ls="--", label="decoded output")
    ax.axvline(rp.trig, color=COL_TRIGGER, ls=":", label="trigger")
    ax.set_yscale("log")
    ax.set_xlabel("DDIM step")
    ax.set_title("raw prediction stays outside P;\nonly the single decode ends inside", fontsize=8.5)
    ax.legend(fontsize=7)
    fig.suptitle(f"sample {k}: prediction trajectory vs the frozen polygon "
                 f"(violation at the end: {b.raw_violation[k, -1]:.1f} px raw, "
                 f"{b.decoded_violation[k]:.1f} px decoded)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def animation_steps(rp, scaler, k: int, path: Path, fps: int = 6) -> None:
    b = rp.batch
    box = _bbox(b, k)
    fig, ax = plt.subplots(figsize=(4.6, 4.9))

    def draw(i):
        ax.clear()
        has_poly = b.phases[k, i] >= 1
        if has_poly:
            verts = b.polygons.vertices[k]
            ax.plot(_close(verts)[:, 0], _close(verts)[:, 1], "-", color=COL_POLY, lw=1.5)
            ax.fill(_close(verts)[:, 0], _close(verts)[:, 1], color=COL_POLY, alpha=0.05)
            ax.scatter(*b.polygons.hs.center[k], marker="+", s=60, color="tab:green")
        x_t = scaler.denorm(rp.states[k, i].reshape(10, 2))
        ax.scatter(x_t[:, 0], x_t[:, 1], s=14, color=COL_NOISE, label="noisy Z_t")
        _star(ax, b.x0_history[k, i], COL_RAW, "raw Z0_hat", lw=1.2, ms=3.0)
        if i == rp.n_steps - 1 and np.isfinite(b.x_final[k]).all():
            _star(ax, b.x_final[k], COL_DEC, "decoded output", lw=1.4, ms=3.0)
        g = b.raw_gauge[k, i]
        ax.set_xlim(box[0], box[1])
        ax.set_ylim(box[2], box[3])
        ax.set_aspect("equal")
        ax.tick_params(labelsize=6)
        ax.set_title(f"sample {k}  step {i}/{rp.n_steps - 1}  t={int(b.timesteps[i])}  "
                     f"[{PHASE_LABELS[int(b.phases[k, i])]}]\n"
                     f"{'g_raw=%.2f' % g if np.isfinite(g) else 'no polygon yet'}",
                     fontsize=8, color=COL_TRIGGER if i == rp.trig else "black")
        ax.legend(fontsize=6, loc="upper left", frameon=False)

    FuncAnimation(fig, draw, frames=rp.n_steps, interval=1000 // fps).save(
        path, writer=PillowWriter(fps=fps))
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Observation figures of the per-step predictions")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--n", type=int, default=16, help="samples drawn")
    ap.add_argument("--rows", type=int, default=4, help="rows of the grid (valid samples)")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--no-gif", action="store_true")
    ap.add_argument("--calibration", default=None)
    ap.add_argument("--bridge-steps", type=int, default=None)
    args = ap.parse_args(argv)

    device = torch.device(args.device if args.device != "auto"
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, _ckpt, cfg, scaler = load_delayed_checkpoint(args.checkpoint, device)
    diffusion = GaussianDiffusion(
        num_timesteps=int(cfg.diffusion["num_timesteps"]),
        schedule=cfg.diffusion["schedule"],
        cosine_s=float(cfg.diffusion.get("cosine_s", 0.008)),
        abar_min=float(cfg.diffusion.get("abar_min", 1e-3)),
    ).to(device)
    outdir = Path(args.outdir) if args.outdir else OUTPUT_ROOT / "eval_test_v2" / "preview"
    outdir.mkdir(parents=True, exist_ok=True)

    rho_cal, sigma_b = _calibration_values(args.calibration)
    rp = capture(model, diffusion, scaler, cfg, args.n, args.seed, device, args.steps,
                 rho_cal=rho_cal, sigma_b=sigma_b, n_bridge_steps=args.bridge_steps)
    ok = np.nonzero(rp.batch.valid)[0]
    picks = ok[: args.rows].tolist()
    print(f"[preview] valid {ok.size}/{args.n}; grid rows {picks}")
    if not picks:
        print("[preview] no valid sample; increase --n or change --seed")
        return 1

    steps = _key_steps(rp, n_cols=6)
    print(f"[preview] trigger at step {rp.trig} (t={int(rp.batch.timesteps[rp.trig])}); "
          f"key steps {steps}")
    figure_grid(rp, scaler, picks, steps, outdir / "predictions_grid.png")
    zoom_steps = sorted(set(steps) | {rp.n_steps - 1})
    for k in picks:
        figure_zoom(rp, scaler, k, zoom_steps, outdir / f"predictions_zoom_{k:02d}.png")
        figure_trajectory(rp, k, outdir / f"predictions_trajectory_{k:02d}.png")
        if not args.no_gif:
            animation_steps(rp, scaler, k, outdir / f"predictions_steps_{k:02d}.gif")
    for k in picks:
        g = rp.batch.raw_gauge[k]
        trace = "  ".join(
            f"step{i}/{PHASE_LABELS[int(rp.batch.phases[k, i])][:3]}/"
            f"{'--' if not np.isfinite(g[i]) else f'{g[i]:.2f}'}"
            for i in sorted(set(steps) | {rp.n_steps - 1})
        )
        print(f"[preview] sample {k:2d} raw Gauge | {trace}  -> decoded "
              f"{rp.batch.decoded_gauge[k]:.3f}")
    print(f"[preview] wrote figures to {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
