"""Step-by-step visualisation of the delayed pipeline (with focus on the switch).

For a few samples this re-runs the sampler with a recording wrapper around the
denoiser, so every DDIM step contributes:

    Z_t (noisy state)  ->  eps_theta  ->  Z0_hat (raw clean prediction, may leave P)

Nothing is mapped inside the loop (plan §4.4).  The single Gauge decode of the last
prediction is drawn separately, and writes

    strip_<k>.png          raw prediction vs noisy state, zoomed on the polygon
    switch_<k>.png         the 5 steps around the trigger, enlarged
    trace_<k>.png          raw Gauge / violation curves with the trigger marked
    replay_<k>.gif         animation over all steps (last frame adds the decode)
    final_<k>.png          trigger prediction -> raw final prediction -> decoded output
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
from .calibration import load_calibration
from .evaluate import load_delayed_checkpoint
from .halfspace_ops import halfspace_gauge
from .sampling import PHASE_LABELS, sample_delayed_batch

OUTPUT_ROOT = EXPERIMENT_ROOT / "outputs" / "delayed_polygon_gauge_diffusion"
CANVAS = 128.0

COL_RAW = "tab:orange"
COL_DEC = "tab:blue"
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

    def forward_post(self, *args, **kwargs):
        return self.inner.forward_post(*args, **kwargs)

    def eval(self):
        self.inner.eval()
        return self

    def train(self, mode: bool = True):
        self.inner.train(mode)
        return self

    def parameters(self):
        return self.inner.parameters()

    def __call__(self, x, t, cond_emb):
        self.states.append(x.detach().cpu().numpy().copy())
        return self.inner(x, t, cond_emb)


@dataclass
class Replay:
    """Everything the figures need, aligned along the DDIM steps."""

    batch: object  # DelayedBatch
    states: np.ndarray  # (B, S, 20) standardised noisy states Z_t

    @property
    def trig(self) -> int:
        return int(np.argmax(self.batch.phases[0] >= 1))

    @property
    def n_steps(self) -> int:
        return int(self.batch.phases.shape[1])


def _close(v: np.ndarray) -> np.ndarray:
    return np.vstack([v, v[:1]])


def _calibration_values(path: str | None) -> tuple[float | None, float | None]:
    """``(rho_cal, sigma_b)`` from the offline calibration file, if given."""
    if not path:
        return None, None
    cal = load_calibration(path)
    return cal.rho_cal, cal.sigma_b


def capture(denoiser, diffusion, scaler, cfg, n_samples: int, seed: int, device, steps: int,
            rho_cal: float | None = None, sigma_b: float | None = None,
            n_bridge_steps: int | None = None) -> Replay:
    rec = _Recorder(denoiser)
    out = sample_delayed_batch(
        rec, diffusion, scaler, cfg.delayed, n_samples=n_samples, steps=steps,
        seed=seed, device=device, canvas_size=cfg.canvas_size,
        rho_cal=rho_cal, sigma_b=sigma_b, n_bridge_steps=n_bridge_steps,
    )
    states = np.stack(rec.states, axis=1)
    return Replay(batch=out, states=states)


def _view_box(batch, k: int, margin: float = 10.0):
    pts = [batch.x0_history[k].reshape(-1, 2)]
    mask = batch.phases >= 1
    if np.any(mask):
        pts.append(batch.polygons.vertices[k])
    pts.append(batch.x_final[k].reshape(-1, 2)[np.isfinite(batch.x_final[k]).all(axis=1)])
    allp = np.concatenate([p for p in pts if np.size(p)], axis=0)
    lo = allp.min(axis=0) - margin
    hi = allp.max(axis=0) + margin
    return (lo[0], hi[0], lo[1], hi[1])


def _draw_polygon(ax, poly_xy, center, alpha=0.05, label="P (frozen)"):
    ax.plot(_close(poly_xy)[:, 0], _close(poly_xy)[:, 1], "-", color=COL_POLY, lw=1.4, label=label)
    ax.fill(_close(poly_xy)[:, 0], _close(poly_xy)[:, 1], color=COL_POLY, alpha=alpha)
    ax.scatter(center[0], center[1], marker="+", s=55, color="tab:green", label="reference c")


def _panel(ax, poly_xy, stars, center, title, note, view=None):
    if poly_xy is not None:
        _draw_polygon(ax, poly_xy, center)
    for star, colour, label in stars:
        ax.plot(_close(star)[:, 0], _close(star)[:, 1], "-o", ms=2.6, lw=1.1, color=colour, label=label)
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
    axes = np.atleast_2d(axes)
    for col, step in enumerate(picks):
        phase = PHASE_LABELS[int(b.phases[k, step])]
        raw = b.x0_history[k, step]
        has_poly = b.phases[k, step] >= 1
        poly_xy = b.polygons.vertices[k] if has_poly else None
        center = b.polygons.hs.center[k] if has_poly else np.zeros(2)
        gb = b.raw_gauge[k, step]
        x_t = scaler.denorm(rp.states[k, step].reshape(10, 2))
        head = f"step {step}  t={int(b.timesteps[step])}  [{phase}]"
        note = f"g_raw={gb:.2f}" if np.isfinite(gb) else "no polygon yet"
        ax = axes[0, col]
        _panel(ax, poly_xy, [(raw, COL_RAW, "raw Z0_hat")], center, head, note, view=view)
        if step == rp.trig:
            ax.set_facecolor("mistyrose")
            ax.set_title(head + "  <-- SWITCH", fontsize=6.5, color=COL_TRIGGER)
        ax2 = axes[1, col]
        ax2.scatter(x_t[:, 0], x_t[:, 1], s=7, color=COL_NOISE, label="noisy Z_t")
        ax2.plot(_close(raw)[:, 0], _close(raw)[:, 1], "-o", ms=2.0, lw=1.0, color=COL_RAW)
        if has_poly:
            ax2.plot(_close(poly_xy)[:, 0], _close(poly_xy)[:, 1], "-", color=COL_POLY, lw=1.0, alpha=0.6)
        ax2.set_xlim(0, CANVAS)
        ax2.set_ylim(0, CANVAS)
        ax2.set_aspect("equal")
        ax2.tick_params(labelsize=5)
        ax2.set_title("noisy Z_t  +  raw prediction", fontsize=6.5)
    axes[0, 0].legend(fontsize=5, loc="upper right", frameon=False)
    axes[1, 0].legend(fontsize=5, loc="upper right", frameon=False)
    fig.suptitle(f"sample {k}: TOP = raw prediction of the network (orange, NOT the output), zoomed on the "
                 f"frozen polygon;\nBOTTOM = noisy latent state Z_t + raw prediction over the whole canvas"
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
        phase = PHASE_LABELS[int(b.phases[k, step])]
        raw = b.x0_history[k, step]
        has_poly = b.phases[k, step] >= 1
        poly_xy = b.polygons.vertices[k] if has_poly else None
        center = b.polygons.hs.center[k] if has_poly else np.zeros(2)
        gb = b.raw_gauge[k, step]
        ax = axes[0, col]
        note = f"g_raw={gb:.2f}" if np.isfinite(gb) else "no polygon yet"
        _panel(ax, poly_xy, [(raw, COL_RAW, "raw Z0_hat")], center,
               f"step {step}  t={int(b.timesteps[step])}  [{phase}]", note, view=view)
        if step == t:
            ax.set_facecolor("mistyrose")
            ax.set_title(f"step {step}  t={int(b.timesteps[t])}  TRIGGER\n"
                         f"polygon built from THIS raw prediction", fontsize=6.5, color=COL_TRIGGER)
        ax2 = axes[1, col]
        x_t = scaler.denorm(rp.states[k, step].reshape(10, 2))
        ax2.scatter(x_t[:, 0], x_t[:, 1], s=9, color=COL_NOISE, label="noisy Z_t")
        if has_poly:
            ax2.plot(_close(poly_xy)[:, 0], _close(poly_xy)[:, 1], "-", color=COL_POLY, lw=1.2)
            ax2.fill(_close(poly_xy)[:, 0], _close(poly_xy)[:, 1], color=COL_POLY, alpha=0.05)
        ax2.plot(_close(raw)[:, 0], _close(raw)[:, 1], "-o", ms=2.2, lw=1.0, color=COL_RAW)
        ax2.set_xlim(0, CANVAS)
        ax2.set_ylim(0, CANVAS)
        ax2.set_aspect("equal")
        ax2.tick_params(labelsize=5)
        ax2.set_title("noisy Z_t  +  raw prediction", fontsize=6.5)
    axes[0, 0].legend(fontsize=5.5, loc="upper right", frameon=False)
    fig.suptitle(
        f"sample {k}: the switch at step {rp.trig}.  Before it both conditions are Null tokens and no polygon "
        f"exists;\nat the trigger the polygon is built from the model's own prediction and frozen; every later "
        f"step is conditioned on it -- but the prediction itself stays unconstrained.", fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.subplots_adjust(hspace=0.30)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def figure_final(rp: Replay, scaler, k: int, path: Path) -> None:
    """Trigger prediction -> final raw prediction -> decoded output."""
    b = rp.batch
    trig, last = rp.trig, rp.n_steps - 1
    view = _view_box(b, k, margin=10.0)
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.6))
    poly_xy = b.polygons.vertices[k]
    center = b.polygons.hs.center[k]

    # (1) the prediction the polygon was built from
    ax = axes[0]
    _draw_polygon(ax, poly_xy, center, alpha=0.05, label="P built here")
    raw_t = b.x0_history[k, trig]
    ax.plot(_close(raw_t)[:, 0], _close(raw_t)[:, 1], "-o", ms=3, lw=1.2, color=COL_RAW,
            label="raw Z0_hat at trigger")
    ax.set_title(f"1) trigger (step {trig}, t={int(b.timesteps[trig])})\n"
                 f"P built from this prediction: {int(b.polygons.n_faces[k])} faces, "
                 f"rho_cal={float(b.polygons.rho_cal):.2f}, "
                 f"g_raw={float(b.polygons.pred_gauge_max[k]):.2f}", fontsize=8)

    # (2) the final raw prediction: still violates P (that is why the decoder exists)
    ax = axes[1]
    _draw_polygon(ax, poly_xy, center)
    raw_f = b.x0_history[k, last]
    hs_k = b.polygons.hs.subset(np.array([k]))
    g = halfspace_gauge(raw_f[None], hs_k)[0]
    outside = g > 1.0
    ax.plot(_close(raw_f)[:, 0], _close(raw_f)[:, 1], "-o", ms=3, lw=1.2, color=COL_RAW,
            label="final raw Z0_hat")
    if np.any(outside):
        ax.scatter(raw_f[outside, 0], raw_f[outside, 1], s=42, facecolors="none",
                   edgecolors=COL_TRIGGER, lw=1.1, label=f"{int(outside.sum())} vertices outside P")
    ax.set_title(f"2) final step {last} (t={int(b.timesteps[last])}): RAW prediction\n"
                 f"violation={b.raw_violation[k, last]:.2f} px, max Gauge={b.raw_gauge[k, last]:.2f}"
                 f" -> allowed to be outside", fontsize=8)

    # (3) the output = one decode of (2): inside P by construction
    ax = axes[2]
    _draw_polygon(ax, poly_xy, center)
    out = b.x_final[k]
    ax.plot(_close(raw_f)[:, 0], _close(raw_f)[:, 1], ":", lw=1.0, color=COL_RAW, alpha=0.6,
            label="raw (reference)")
    ax.plot(_close(out)[:, 0], _close(out)[:, 1], "-o", ms=3, lw=1.3, color=COL_DEC,
            label="OUTPUT = D_P(raw)")
    ax.set_title(f"3) output = D_P(Z0_hat), lambda = 1\n"
                 f"violation={b.decoded_violation[k]:.2f} px, max Gauge={b.decoded_gauge[k]:.2f}"
                 f" -> strictly inside P", fontsize=8, color="darkgreen")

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
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))

    ax = axes[0]
    ax.plot(steps, b.raw_gauge[k], color=COL_RAW, label="max Gauge of the raw Z0_hat")
    ax.axhline(1.0, color="r", lw=0.9, ls=":", label="P boundary (g = 1)")
    ax.axhline(b.decoded_gauge[k], color=COL_DEC, lw=1.4, ls="--", label="decoded output")
    ax.axvline(rp.trig, color=COL_TRIGGER, ls=":", label="trigger")
    ax.set_yscale("log")
    ax.set_xlabel("DDIM step")
    ax.set_title("raw prediction stays outside P; only the decode is inside")
    ax.legend(fontsize=7)

    ax = axes[1]
    ax.plot(steps, b.raw_violation[k], color=COL_RAW, label="violation(raw)")
    ax.axhline(0.0, color=COL_DEC, lw=1.4, ls="--", label="violation(decoded) = 0")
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
        has_poly = b.phases[k, i] >= 1
        ax.set_xlim(0, CANVAS)
        ax.set_ylim(0, CANVAS)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=6)
        if has_poly:
            poly_xy = b.polygons.vertices[k]
            _draw_polygon(ax, poly_xy, b.polygons.hs.center[k], alpha=0.05)
        x_t = scaler.denorm(rp.states[k, i].reshape(10, 2))
        ax.scatter(x_t[:, 0], x_t[:, 1], s=18, color=COL_NOISE, label="noisy Z_t")
        ax.plot(_close(b.x0_history[k, i])[:, 0], _close(b.x0_history[k, i])[:, 1],
                "-o", ms=3, lw=1.2, color=COL_RAW, label="raw Z0_hat")
        if i == rp.n_steps - 1 and np.isfinite(b.x_final[k]).all():
            ax.plot(_close(b.x_final[k])[:, 0], _close(b.x_final[k])[:, 1],
                    "-o", ms=3, lw=1.3, color=COL_DEC, label="decoded output")
        phase = PHASE_LABELS[int(b.phases[k, i])]
        g = b.raw_gauge[k, i]
        ax.set_title(f"step {i}/{rp.n_steps - 1}   t={int(b.timesteps[i])}   [{phase}]\n"
                     f"g(raw)={0.0 if not np.isfinite(g) else g:.2f}", fontsize=8,
                     color=COL_TRIGGER if i == rp.trig else "black")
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
            "phase": PHASE_LABELS[int(b.phases[k, i])],
            "raw_gauge": float(b.raw_gauge[k, i]),
            "raw_violation": float(b.raw_violation[k, i]),
            "noisy_z_t": scaler.denorm(rp.states[k, i].reshape(10, 2)).tolist(),
            "raw_z0": b.x0_history[k, i].tolist(),
        })
    mask = b.polygons.hs.mask[k]
    return {
        "sample": k,
        "trigger_step": rp.trig,
        "trigger_timestep": int(b.timesteps[rp.trig]),
        "n_null_steps": int(np.sum(b.phases == 0)),
        "n_conditioned_steps": int(np.sum(b.phases >= 2)),
        "decoder": {"lambda": 1.0, "calls": 1, "inside_ddim_loop": False},
        "polygon": {
            "vertices": b.polygons.vertices[k].tolist(),
            "center": b.polygons.hs.center[k].tolist(),
            "normals": b.polygons.hs.normals[k][mask].tolist(),
            "d": b.polygons.hs.d[k][mask].tolist(),
            "rho_cal": float(b.polygons.rho_cal),
            "pred_gauge_max": float(b.polygons.pred_gauge_max[k]),
            "n_faces": int(b.polygons.n_faces[k]),
            "slack_px_max": float(np.max(b.polygons.mu[k][mask])),
            "center_offset_ratio": float(b.polygons.center_offset_ratio[k]),
            "lambda_m": float(b.lambda_m[k]),
            "gauge_max_at_trigger": float(b.gauge_max_m[k]),
            "handoff_roundtrip_px": float(b.handoff_roundtrip[k]),
        },
        "final": {
            "raw_z0": b.x0_raw_final[k].tolist(),
            "decoded": b.x_final[k].tolist(),
            "raw_max_gauge": float(b.raw_gauge[k, -1]),
            "raw_max_violation": float(b.raw_violation[k, -1]),
            "decoded_max_gauge": float(b.decoded_gauge[k]),
            "decoded_max_violation": float(b.decoded_violation[k]),
            "relative_displacement": float(b.rel_displacement[k]),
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
    outdir = Path(args.outdir) if args.outdir else OUTPUT_ROOT / "eval_test" / "visualization"
    outdir.mkdir(parents=True, exist_ok=True)
    rho_cal, sigma_b = _calibration_values(args.calibration)

    rp = capture(model, diffusion, scaler, cfg, args.n, args.seed, device, args.steps,
                 rho_cal=rho_cal, sigma_b=sigma_b, n_bridge_steps=args.bridge_steps)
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
            "strip": "TOP row = raw Z0_hat of the network at that step (no map is applied); "
                     "BOTTOM row = the noisy latent state Z_t (grey) plus the raw prediction",
            "switch": "the 5 steps around the trigger; the polygon appears at the trigger and is frozen",
            "trace": "raw Gauge per step (always above the g = 1 boundary) and the decoded value",
            "final": "trigger prediction -> final RAW prediction (violates P) -> the single decode "
                     "D_P(raw) (inside P): the decoder constrains the output, not the prediction",
            "replay": "animated version of the strip; the last frame adds the decoded output",
        },
    }, outdir / "index.json")
    print(f"[viz] wrote {len(files)} files to {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
