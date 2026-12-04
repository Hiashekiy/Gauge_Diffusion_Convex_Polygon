"""Step-by-step visualisation of the delayed pipeline (with focus on the switch).

For a few samples this re-runs the sampler with a recording wrapper around the
denoiser, so every DDIM step contributes:

    X_t (noisy state)  ->  eps_theta  ->  X0_hat (raw clean prediction)
                       ->  F_{P,lambda}(X0_hat) (Gauge-mapped prediction)

and writes

    strip_<k>.png          raw prediction vs noisy state / mapped prediction
    switch_<k>.png         the 5 steps around the trigger, enlarged
    trace_<k>.png          lambda / gauge / violation curves with the trigger marked
    replay_<k>.gif         animation over all steps
    steps_<k>.json         the per-step numbers the figures show

Nothing is trained here and no Ground Truth enters the sampling path.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from ..diffusion.gaussian_diffusion import GaussianDiffusion
from ..utils import EXPERIMENT_ROOT, dump_json
from .evaluate import load_delayed_checkpoint
from .halfspace_ops import gauge_map_lambda
from .sampling import PHASE_LABELS, sample_delayed_batch

OUTPUT_ROOT = EXPERIMENT_ROOT / "outputs" / "delayed_polygon_gauge_diffusion"
CANVAS = 128.0

COL_RAW = "tab:orange"
COL_MAP = "tab:blue"
COL_POLY = "black"
COL_NOISE = "0.72"
COL_TRIGGER = "crimson"


class _Recorder:
    """Forwarding wrapper that stores every noisy state handed to the model."""

    def __init__(self, inner):
        self.inner = inner
        self.states: list[np.ndarray] = []

    def condition(self, *args, **kwargs):
        return self.inner.condition(*args, **kwargs)

    def __call__(self, x, t, cond_emb):
        self.states.append(x.detach().cpu().numpy().copy())
        return self.inner(x, t, cond_emb)


@dataclass
class Replay:
    """Everything the figures need, aligned along the DDIM steps."""

    batch: object  # DelayedBatch
    states: np.ndarray  # (B, S, 20) standardised noisy states X_t
    mapped: np.ndarray  # (B, S, 10, 2) Gauge-mapped clean predictions

    @property
    def trig(self) -> int:
        return int(np.argmax(self.batch.phases >= 1))

    @property
    def n_steps(self) -> int:
        return int(self.batch.phases.size)


def _close(v: np.ndarray) -> np.ndarray:
    return np.vstack([v, v[:1]])


def capture(denoiser, diffusion, scaler, cfg, n_samples: int, seed: int, device, steps: int) -> Replay:
    rec = _Recorder(denoiser)
    out = sample_delayed_batch(
        rec, diffusion, scaler, cfg.delayed, n_samples=n_samples, steps=steps,
        seed=seed, device=device,
    )
    states = np.stack(rec.states, axis=1)
    mapped = np.full_like(out.x0_history, np.nan)
    for i in range(out.phases.size):
        if out.phases[i] >= 1:
            mapped[:, i] = gauge_map_lambda(out.x0_history[:, i], out.polygons.hs, out.lambdas[:, i])
    return Replay(batch=out, states=states, mapped=mapped)


def _scaled_polygon(poly_xy: np.ndarray, center: np.ndarray, lam: float) -> np.ndarray:
    """Vertices of ``{x : a_j^T (x - c) <= lam * d_j}`` = c + lam * (P - c).

    This is the region the Gauge-mapped prediction is guaranteed to fall into at
    multiplier ``lam``; it shrinks onto ``P`` as ``lam -> 1``.
    """
    return center + lam * (poly_xy - center)


def _view_box(batch, k: int, margin: float = 10.0):
    pts = [batch.x0_history[k].reshape(-1, 2)]
    mask = batch.phases >= 1
    if np.any(mask):
        pts.append(batch.polygons.vertices[k])
        pts.append(batch.x0_history[k][mask].reshape(-1, 2))
    allp = np.concatenate(pts, axis=0)
    lo = allp.min(axis=0) - margin
    hi = allp.max(axis=0) + margin
    return (lo[0], hi[0], lo[1], hi[1])


def _panel(ax, poly_xy, raw, mapped, center, title, note, lam=None, show_mapped=True, view=None):
    if poly_xy is not None:
        ax.plot(_close(poly_xy)[:, 0], _close(poly_xy)[:, 1], "-", color=COL_POLY, lw=1.4,
                label="P (frozen)")
        ax.fill(_close(poly_xy)[:, 0], _close(poly_xy)[:, 1], color=COL_POLY, alpha=0.05)
        ax.scatter(center[0], center[1], marker="+", s=55, color="tab:green", label="reference c")
        # only draw the reachable set while it still fits the view (lam >> 1 is off-canvas)
        if lam is not None and np.isfinite(lam) and 1.001 < lam <= 3.0:
            sp = _scaled_polygon(poly_xy, center, lam)
            ax.plot(_close(sp)[:, 0], _close(sp)[:, 1], "--", color="tab:green", lw=0.9, alpha=0.75,
                    label="λ-scaled P (reachable set)")
    ax.plot(_close(raw)[:, 0], _close(raw)[:, 1], "-o", ms=2.6, lw=1.1, color=COL_RAW, label="raw X0_hat")
    if show_mapped:
        ax.plot(_close(mapped)[:, 0], _close(mapped)[:, 1], "-o", ms=2.6, lw=1.1, color=COL_MAP,
                label="Gauge-mapped")
    if view is None:
        ax.set_xlim(0, CANVAS)
        ax.set_ylim(0, CANVAS)
    else:
        ax.set_xlim(view[0], view[1])
        ax.set_ylim(view[2], view[3])
    ax.set_aspect("equal")
    ax.tick_params(labelsize=5)
    ax.set_title(title, fontsize=7)
    ax.text(0.015, 0.015, note, transform=ax.transAxes, ha="left", va="bottom", fontsize=5.6,
            color="0.15", bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.2))


def figure_strip(rp: Replay, scaler, k: int, picks: list[int], path: Path) -> None:
    b = rp.batch
    view = _view_box(b, k)
    fig, axes = plt.subplots(2, len(picks), figsize=(2.5 * len(picks), 5.9))
    for col, step in enumerate(picks):
        phase = PHASE_LABELS[int(b.phases[step])]
        raw = b.x0_history[k, step]
        mapped = rp.mapped[k, step]
        has_poly = b.phases[step] >= 1
        poly_xy = b.polygons.vertices[k] if has_poly else None
        center = b.polygons.hs.center[k] if has_poly else np.zeros(2)
        lam, gb, ga = b.lambdas[k, step], b.gauge_before[k, step], b.gauge_after[k, step]
        va = b.violation_after[k, step]
        x_t = scaler.denorm(rp.states[k, step].reshape(10, 2))
        head = f"step {step}  t={int(b.timesteps[step])}  [{phase}]"
        note = f"λ={lam:.2f}  g_raw={gb:.2f}  g_map={ga:.2f}" if has_poly else "no polygon yet"
        ax = axes[0, col]
        # both curves are always drawn: grey-orange = raw network prediction (NOT the
        # output), blue = F_{P,lam}(raw) which is what the DDIM update consumes
        _panel(ax, poly_xy, raw, mapped, center, head, note, lam=lam, show_mapped=has_poly, view=view)
        if step == rp.trig:
            ax.set_facecolor("mistyrose")
            ax.set_title(head + "  <-- SWITCH", fontsize=6.5, color=COL_TRIGGER)
        ax2 = axes[1, col]
        ax2.scatter(x_t[:, 0], x_t[:, 1], s=7, color=COL_NOISE, label="noisy X_t")
        ax2.plot(_close(mapped)[:, 0], _close(mapped)[:, 1], "-o", ms=2.0, lw=1.0, color=COL_MAP)
        if has_poly:
            ax2.plot(_close(poly_xy)[:, 0], _close(poly_xy)[:, 1], "-", color=COL_POLY, lw=1.0, alpha=0.6)
        ax2.set_xlim(0, CANVAS)
        ax2.set_ylim(0, CANVAS)
        ax2.set_aspect("equal")
        ax2.tick_params(labelsize=5)
        ax2.set_title("noisy X_t  +  mapped prediction", fontsize=6.5)
        ax2.text(0.015, 0.015, f"violation(mapped)={va:.2f}", transform=ax2.transAxes, ha="left",
                 va="bottom", fontsize=5.6, color="0.15",
                 bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.2))
    axes[0, 0].legend(fontsize=5, loc="upper right", frameon=False)
    axes[1, 0].legend(fontsize=5, loc="upper right", frameon=False)
    fig.suptitle(f"sample {k}: TOP = raw prediction (orange, NOT the output) vs Gauge-mapped prediction "
                 f"(blue = what is returned), zoomed on the frozen polygon;\n"
                 f"BOTTOM = noisy state X_t + mapped prediction over the whole canvas"
                 f"   |   trigger at step {rp.trig}", fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.subplots_adjust(hspace=0.30)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def figure_switch(rp: Replay, scaler, k: int, path: Path) -> None:
    b = rp.batch
    t = rp.trig
    picks = [max(0, t - 2), max(0, t - 1), t, min(t + 1, rp.n_steps - 1), min(t + 2, rp.n_steps - 1)]
    view = _view_box(b, k, margin=8.0)
    fig, axes = plt.subplots(2, len(picks), figsize=(3.1 * len(picks), 6.8))
    for col, step in enumerate(picks):
        phase = PHASE_LABELS[int(b.phases[step])]
        raw = b.x0_history[k, step]
        mapped = rp.mapped[k, step]
        has_poly = b.phases[step] >= 1
        poly_xy = b.polygons.vertices[k] if has_poly else None
        center = b.polygons.hs.center[k] if has_poly else np.zeros(2)
        lam, gb, ga = b.lambdas[k, step], b.gauge_before[k, step], b.gauge_after[k, step]
        ax = axes[0, col]
        note = f"λ={lam:.2f}  g_raw={gb:.2f}  g_map={ga:.2f}" if has_poly else "no polygon yet"
        _panel(ax, poly_xy, raw, mapped, center,
               f"step {step}  t={int(b.timesteps[step])}  [{phase}]", note,
               lam=lam, show_mapped=has_poly, view=view)
        if step == t:
            ax.set_facecolor("mistyrose")
            ax.set_title(f"step {step}  t={int(b.timesteps[step])}  TRIGGER\n"
                         f"polygon built from THIS raw prediction", fontsize=6.5, color=COL_TRIGGER)
        ax2 = axes[1, col]
        x_t = scaler.denorm(rp.states[k, step].reshape(10, 2))
        ax2.scatter(x_t[:, 0], x_t[:, 1], s=9, color=COL_NOISE, label="noisy X_t")
        if has_poly:
            ax2.plot(_close(poly_xy)[:, 0], _close(poly_xy)[:, 1], "-", color=COL_POLY, lw=1.2)
            ax2.fill(_close(poly_xy)[:, 0], _close(poly_xy)[:, 1], color=COL_POLY, alpha=0.05)
        ax2.plot(_close(raw)[:, 0], _close(raw)[:, 1], "-o", ms=2.2, lw=1.0, color=COL_RAW)
        ax2.set_xlim(0, CANVAS)
        ax2.set_ylim(0, CANVAS)
        ax2.set_aspect("equal")
        ax2.tick_params(labelsize=5)
        ax2.set_title("noisy X_t  +  raw prediction", fontsize=6.5)
    axes[0, 0].legend(fontsize=5.5, loc="upper right", frameon=False)
    fig.suptitle(
        f"sample {k}: the switch at step {rp.trig}.  Before it both conditions are Null tokens and no polygon "
        f"exists;\nat the trigger the polygon is built from the model's own prediction and frozen; every later "
        f"step is conditioned on it and the Gauge map is applied.", fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.subplots_adjust(hspace=0.30)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def figure_final(rp: Replay, scaler, k: int, path: Path) -> None:
    """Trigger prediction -> final raw prediction -> final output (the mapped one)."""
    b = rp.batch
    trig, last = rp.trig, rp.n_steps - 1
    view = _view_box(b, k, margin=10.0)
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.6))

    def draw_poly(ax):
        poly_xy = b.polygons.vertices[k]
        ax.plot(_close(poly_xy)[:, 0], _close(poly_xy)[:, 1], "-", color=COL_POLY, lw=1.6)
        ax.fill(_close(poly_xy)[:, 0], _close(poly_xy)[:, 1], color=COL_POLY, alpha=0.05)
        hs = b.polygons.hs
        c = hs.center[k]
        ax.scatter(c[0], c[1], marker="+", s=60, color="tab:green")

    # (1) the prediction the polygon was built from
    ax = axes[0]
    draw_poly(ax)
    raw_t = b.x0_history[k, trig]
    ax.plot(_close(raw_t)[:, 0], _close(raw_t)[:, 1], "-o", ms=3, lw=1.2, color=COL_RAW,
            label="raw X0_hat at trigger")
    ax.set_title(f"1) trigger (step {trig}, t={int(b.timesteps[trig])})\n"
                 f"polygon P built from this prediction: C={b.polygons.collision_ratio[k]:.2f}, "
                 f"G_m={b.polygons.max_gauge[k]:.2f}, lambda_m={b.polygons.lambda_initial[k]:.1f}",
                 fontsize=8)

    # (2) the final raw prediction: still violates P (that is *why* the map is needed)
    ax = axes[1]
    draw_poly(ax)
    raw_f = b.x0_history[k, last]
    g_raw = b.halfspace_gauge_points(raw_f) if hasattr(b, "halfspace_gauge_points") else None
    ax.plot(_close(raw_f)[:, 0], _close(raw_f)[:, 1], "-o", ms=3, lw=1.2, color=COL_RAW,
            label="final raw X0_hat")
    from .halfspace_ops import halfspace_gauge

    hs_k = b.polygons.hs.subset(np.array([k]))
    g = halfspace_gauge(raw_f[None], hs_k)[0]
    outside = g > 1.0
    if np.any(outside):
        ax.scatter(raw_f[outside, 0], raw_f[outside, 1], s=42, facecolors="none",
                   edgecolors=COL_TRIGGER, lw=1.1, label=f"{int(outside.sum())} vertices outside P")
    ax.set_title(f"2) final step {last} (t={int(b.timesteps[last])}): RAW network prediction\n"
                 f"violation={b.violation_before[k, last]:.2f} px, max gauge={b.gauge_before[k, last]:.2f} "
                 f"-> outside P", fontsize=8)

    # (3) the output = F_{P,1}(raw): inside P by construction
    ax = axes[2]
    draw_poly(ax)
    out = b.x_final[k]
    ax.plot(_close(raw_f)[:, 0], _close(raw_f)[:, 1], ":", lw=1.0, color=COL_RAW, alpha=0.6,
            label="raw (reference)")
    ax.plot(_close(out)[:, 0], _close(out)[:, 1], "-o", ms=3, lw=1.3, color=COL_MAP,
            label="OUTPUT = F_{P,1}(raw)")
    ax.set_title(f"3) output = F_(P,1)(raw)  (lambda=1)\n"
                 f"violation={b.violation_after[k, last]:.2f} px, max gauge={b.gauge_after[k, last]:.2f} "
                 f"-> strictly inside P", fontsize=8, color="darkgreen")

    for ax in axes:
        ax.set_xlim(view[0], view[1])
        ax.set_ylim(view[2], view[3])
        ax.set_aspect("equal")
        ax.tick_params(labelsize=6)
        ax.legend(fontsize=6, loc="upper right", frameon=False)
    fig.suptitle(f"sample {k}: the polygon constrains the OUTPUT, not the raw prediction.  "
                 f"The orange star in step 2 is what the network predicts; the blue star in step 3 is what "
                 f"the sampler returns.", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=170)
    plt.close(fig)


def figure_trace(rp: Replay, k: int, path: Path) -> None:
    b = rp.batch
    steps = np.arange(rp.n_steps)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.4))

    ax = axes[0]
    ax.plot(steps, b.lambdas[k], color="tab:green", label="λ")
    ax.axvline(rp.trig, color=COL_TRIGGER, ls=":", label="trigger")
    ax.set_yscale("log")
    ax.set_xlabel("DDIM step")
    ax.set_title("Gauge multiplier")
    ax.legend(fontsize=7)

    ax = axes[1]
    ax.plot(steps, b.gauge_before[k], color=COL_RAW, label="gauge(raw X0_hat)")
    ax.plot(steps, b.gauge_after[k], color=COL_MAP, label="gauge(mapped)")
    ax.plot(steps, b.lambdas[k], color="tab:green", ls="--", lw=0.9, label="λ")
    ax.axhline(1.0, color="k", lw=0.7, ls=":")
    ax.axvline(rp.trig, color=COL_TRIGGER, ls=":")
    ax.set_yscale("log")
    ax.set_xlabel("DDIM step")
    ax.set_title("gauge of the clean prediction (stays below λ)")
    ax.legend(fontsize=7)

    ax = axes[2]
    ax.plot(steps, b.violation_before[k], color=COL_RAW, label="violation(raw)")
    ax.plot(steps, b.violation_after[k], color=COL_MAP, label="violation(mapped)")
    ax.axvline(rp.trig, color=COL_TRIGGER, ls=":")
    ax.set_xlabel("DDIM step")
    ax.set_ylabel("px")
    ax.set_title("half-space violation (0 = strictly inside P)")
    ax.legend(fontsize=7)

    fig.suptitle(f"sample {k}: per-step trace  (trigger at step {rp.trig}, t={int(b.timesteps[rp.trig])})",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def animation_replay(rp: Replay, scaler, k: int, path: Path, fps: int = 5) -> None:
    b = rp.batch
    fig, ax = plt.subplots(figsize=(4.2, 4.8))

    def draw(i):
        ax.clear()
        has_poly = b.phases[i] >= 1
        ax.set_xlim(0, CANVAS)
        ax.set_ylim(0, CANVAS)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=6)
        if has_poly:
            poly_xy = b.polygons.vertices[k]
            ax.plot(_close(poly_xy)[:, 0], _close(poly_xy)[:, 1], "-", color=COL_POLY, lw=1.3)
            ax.fill(_close(poly_xy)[:, 0], _close(poly_xy)[:, 1], color=COL_POLY, alpha=0.05)
            lam_now = float(b.lambdas[k, i])
            if np.isfinite(lam_now) and 1.001 < lam_now <= 3.0:
                sp = _scaled_polygon(poly_xy, b.polygons.hs.center[k], lam_now)
                ax.plot(_close(sp)[:, 0], _close(sp)[:, 1], "--", color="tab:green", lw=0.9, alpha=0.75,
                        label="λ-scaled P")
        x_t = scaler.denorm(rp.states[k, i].reshape(10, 2))
        ax.scatter(x_t[:, 0], x_t[:, 1], s=18, color=COL_NOISE, label="noisy X_t")
        ax.plot(_close(b.x0_history[k, i])[:, 0], _close(b.x0_history[k, i])[:, 1],
                "-o", ms=3, lw=1.2, color=COL_RAW, label="raw X0_hat")
        if has_poly:
            ax.plot(_close(rp.mapped[k, i])[:, 0], _close(rp.mapped[k, i])[:, 1],
                    "-o", ms=3, lw=1.2, color=COL_MAP, label="mapped")
        phase = PHASE_LABELS[int(b.phases[i])]
        ax.set_title(f"step {i}/{rp.n_steps - 1}   t={int(b.timesteps[i])}   [{phase}]\n"
                     f"λ={b.lambdas[k, i]:.2f}    violation(mapped)="
                     f"{0.0 if not np.isfinite(b.violation_after[k, i]) else b.violation_after[k, i]:.2f}",
                     fontsize=8, color=COL_TRIGGER if i == rp.trig else "black")
        ax.legend(fontsize=6, loc="upper left", frameon=False)

    FuncAnimation(fig, draw, frames=rp.n_steps, interval=1000 // fps).save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)


def step_records(rp: Replay, scaler, k: int) -> dict:
    b = rp.batch
    rows = []
    for i in range(rp.n_steps):
        rows.append({
            "step": i,
            "timestep": int(b.timesteps[i]),
            "phase": PHASE_LABELS[int(b.phases[i])],
            "lambda": float(b.lambdas[k, i]),
            "gauge_raw": float(b.gauge_before[k, i]),
            "gauge_mapped": float(b.gauge_after[k, i]),
            "violation_raw": float(b.violation_before[k, i]),
            "violation_mapped": float(b.violation_after[k, i]),
            "relative_displacement": float(b.rel_displacement[k, i]),
            "noisy_x_t": scaler.denorm(rp.states[k, i].reshape(10, 2)).tolist(),
            "raw_x0": b.x0_history[k, i].tolist(),
            "mapped_x0": rp.mapped[k, i].tolist(),
        })
    mask = b.polygons.hs.mask[k]
    return {
        "sample": k,
        "trigger_step": rp.trig,
        "trigger_timestep": int(b.timesteps[rp.trig]),
        "n_null_steps": int(np.sum(b.phases == 0)),
        "n_conditioned_steps": int(np.sum(b.phases >= 2)),
        "polygon": {
            "vertices": b.polygons.vertices[k].tolist(),
            "center": b.polygons.hs.center[k].tolist(),
            "normals": b.polygons.hs.normals[k][mask].tolist(),
            "d": b.polygons.hs.d[k][mask].tolist(),
            "collision_ratio": float(b.polygons.collision_ratio[k]),
            "max_gauge": float(b.polygons.max_gauge[k]),
            "lambda_initial": float(b.polygons.lambda_initial[k]),
        },
        "steps": rows,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Step-by-step visualisation of the delayed pipeline")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--n", type=int, default=8, help="samples drawn to pick from")
    ap.add_argument("--picks", type=int, default=3, help="how many valid samples to draw figures for")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--no-gif", action="store_true")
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
    outdir = Path(args.outdir) if args.outdir else OUTPUT_ROOT / "eval_test" / "visualization"
    outdir.mkdir(parents=True, exist_ok=True)

    rp = capture(model, diffusion, scaler, cfg, args.n, args.seed, device, args.steps)
    picks = np.nonzero(rp.batch.valid)[0][: args.picks].tolist()
    print(f"[viz] valid {int(rp.batch.valid.sum())}/{args.n}; visualising {picks}")
    if not picks:
        print("[viz] no valid sample in this draw; increase --n or change --seed")
        return 1

    t = rp.trig
    strip_steps = sorted(set(
        [0, max(0, t - 6), max(0, t - 2), max(0, t - 1), t, min(rp.n_steps - 1, t + 1),
         min(rp.n_steps - 1, t + 3), min(rp.n_steps - 1, t + 8), (t + rp.n_steps) // 2, rp.n_steps - 1]
    ))
    files = []
    for k in picks:
        dump_json(step_records(rp, scaler, k), outdir / f"steps_{k:02d}.json")
        figure_strip(rp, scaler, k, strip_steps, outdir / f"strip_{k:02d}.png")
        figure_switch(rp, scaler, k, outdir / f"switch_{k:02d}.png")
        figure_trace(rp, k, outdir / f"trace_{k:02d}.png")
        figure_final(rp, scaler, k, outdir / f"final_{k:02d}.png")
        if not args.no_gif:
            animation_replay(rp, scaler, k, outdir / f"replay_{k:02d}.gif")
        files += [f"strip_{k:02d}.png", f"switch_{k:02d}.png", f"trace_{k:02d}.png",
                  f"final_{k:02d}.png", f"steps_{k:02d}.json"]
        if not args.no_gif:
            files.append(f"replay_{k:02d}.gif")
    dump_json({
        "checkpoint": args.checkpoint,
        "seed": args.seed,
        "steps": args.steps,
        "trigger_timestep": int(cfg.delayed.trigger_timestep),
        "trigger_step_index": t,
        "strip_steps": strip_steps,
        "samples": picks,
        "files": files,
        "how_to_read": {
            "strip": "TOP row = raw X0_hat of the network at that step; BOTTOM row = the noisy state X_t "
                     "(grey) plus the Gauge-mapped prediction that the DDIM update consumes",
            "switch": "the 5 steps around the trigger; the polygon appears at the trigger and is frozen",
            "trace": "lambda, gauge of the clean prediction, and half-space violation per step",
            "final": "trigger prediction -> final RAW prediction (violates P) -> final output "
                     "F_(P,1)(raw) (inside P): the map constrains the output, not the raw prediction",
            "replay": "animated version of the strip",
        },
    }, outdir / "index.json")
    print(f"[viz] wrote {len(files)} files to {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
