"""Trace one trained gauge sampler step by step and show the constraint state.

The report tables only ever see the final ``x̂0``; this script opens the sampler
and records ``x̂0`` at **every** DDIM transition, decodes each of them through
``F_P`` exactly like the evaluation pipeline does (``methods.decode``), and
measures the geometry that the polygon imposes at that moment:

* ``max_gauge``            — where the predicted vertices sit in the gauge field,
* ``min_margin_px``        — how close the closest vertex is to a wall,
* ``scale_frac = R/R_allow`` — outer radius over the largest radius the polygon
  allows in those directions (``R_allow = R_gt/α``, so the target star sits at
  ``α`` and a value above 1 means the star has outgrown its own constraint),
* ``tip_valley_ratio``     — the pentagram identity ``ρ = 0.381966``,
* ``rmse_px``              — vertex RMSE against the ground-truth star.

Everything lands in one run directory: per-step CSV/JSON, the decoded stars, and
three figures (step grid, constraint curves, per-sample ghost trajectory).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from ..data.dataset import load_split
from ..diffusion.ddim import ddim_sample
from ..diffusion.methods import DecodeContext, decode
from ..diffusion.sample import load_bundle
from ..geometry.gauge import Gauge
from ..infer import find_default_checkpoint
from .metrics import shape_metrics
from ..utils import (
    DATA_DIR,
    OUTPUT_DIR,
    dump_json,
    git_sha,
    make_run_dir,
    python_environment,
    sha256_file,
    set_seed,
)

STAR_COLOR = "#d62728"
RAW_COLOR = "#1f77b4"  # x̂0 before F_P
GT_COLOR = "#2ca02c"
LIMIT_COLOR = "#7f7f7f"
POLY_EDGE = "#1f4e79"
POLY_FILL = "#e7eef7"


# --------------------------------------------------------------------------- data


def resolve_dataset(name: str) -> Path:
    """``auto`` -> newest ``outputs/.../data/dataset_*/test.npz``."""
    if name != "auto":
        path = Path(name)
        if not path.exists():
            raise FileNotFoundError(f"dataset not found: {name}")
        return path
    candidates = sorted((DATA_DIR).glob("dataset_*/test.npz"))
    if not candidates:
        raise FileNotFoundError(f"no dataset under {OUTPUT_DIR / 'data'}")
    return candidates[-1]


def key_steps_for(steps: int, delay: int) -> np.ndarray:
    """Panel indices: always 0, the last unconditioned step, the first conditioned one,
    then four evenly spaced over the conditioned tail."""
    marks = [0]
    if delay:
        marks += [delay - 1, delay]
    tail = np.linspace(max(delay, 1), steps - 1, 4).round().astype(int)
    return np.unique(np.clip(np.concatenate([marks, tail]), 0, steps - 1))


def closed(points: np.ndarray) -> np.ndarray:
    return np.vstack([points, points[:1]])


# ------------------------------------------------------------------------ tracing


def condition_schedule(cond: torch.Tensor, delay: int):
    """Condition getter: a blank vector for the first ``delay`` calls, then ``cond``.

    The model was never trained with a null token, so "no polygon" is just the zero
    embedding; ``delay=0`` returns ``cond`` on every call (identical to the plain path).
    """
    blank = torch.zeros_like(cond)
    calls = {"n": 0}

    def get() -> torch.Tensor:
        out = blank if calls["n"] < delay else cond
        calls["n"] += 1
        return out

    return get


def trace_sample(
    bundle,
    split,
    index: int,
    steps: int,
    seed: int,
    device: torch.device,
    cond_delay: int = 0,
) -> dict:
    """Run the sampler for one sample, recording ``x̂0`` and the geometry it implies.

    ``cond_delay`` drops the polygon condition for the first that many denoiser calls
    (the model then runs on its unconditional prior); the decode is unaffected, so the
    star is still read through ``F_P``.
    """
    one = split.subset(np.array([index]))
    ctx = DecodeContext.from_split(one)
    hs = ctx.halfspaces[0]
    gauge = Gauge(hs)
    arrays = split.arrays

    edge_feats = torch.as_tensor(one.edge_feats, dtype=torch.float32, device=device)
    edge_mask = torch.as_tensor(one.edge_mask, dtype=torch.float32, device=device)
    globals_ = torch.as_tensor(one.globals, dtype=torch.float32, device=device)
    cond = bundle.encoder(edge_feats, edge_mask, globals_)
    next_cond = condition_schedule(cond, cond_delay)

    def denoise_fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return bundle.model(x, t, next_cond())

    estimates: list[np.ndarray] = []
    times: list[int] = []

    def on_step(_i: int, t: int, x0: torch.Tensor) -> None:
        estimates.append(x0.detach().cpu().numpy()[0].reshape(10, 2).astype(np.float64))
        times.append(int(t))

    generator = torch.Generator(device=device).manual_seed(seed * 100_000 + index)
    ddim_sample(
        denoise_fn,
        (1, 20),
        bundle.diffusion,
        steps=steps,
        eta=0.0,
        generator=generator,
        device=device,
        on_step=on_step,
    )

    oracle = np.asarray(arrays["star_vertices"][index], dtype=np.float64)
    center = np.asarray(arrays["gauge_center"][index], dtype=np.float64)
    normals = np.asarray(arrays["halfspace_normals"][index][: int(arrays["edge_count"][index])])
    offsets = np.asarray(arrays["halfspace_offsets"][index][: int(arrays["edge_count"][index])])
    alpha = float(arrays["star_controls"][index][1])
    r_gt = float(np.linalg.norm(oracle - center, axis=1)[0::2].mean())
    r_allow = r_gt / max(alpha, 1e-9)

    stars, raws, rows = [], [], []
    for step, (t, x0) in enumerate(zip(times, estimates)):
        star = decode("gauge", x0[None], bundle.scaler, ctx)[0][0]
        raw = bundle.scaler.denorm(x0).reshape(10, 2)  # model output, F_P NOT applied
        stars.append(star)
        raws.append(raw)
        margins = offsets[None, :] - star @ normals.T
        g = np.atleast_1d(gauge.gauge_points(star))
        radii = np.linalg.norm(star - center, axis=1)
        r_pred = float(radii[0::2].mean())
        sm = shape_metrics(star, oracle)
        raw_margins = offsets[None, :] - raw @ normals.T
        raw_g = np.atleast_1d(gauge.gauge_points(raw))
        raw_radii = np.linalg.norm(raw - center, axis=1)
        sm_raw = shape_metrics(raw, oracle)
        rows.append(
            {
                "sample": int(index),
                "step": step,
                "t": t,
                "conditioned": int(step >= cond_delay),
                "max_gauge": float(g.max()),
                "min_margin_px": float(margins.min()),
                "n_violating": int((margins.max(axis=1) < -1e-6).sum()),
                "r_pred_px": r_pred,
                "r_gt_px": r_gt,
                "r_allow_px": r_allow,
                "scale_frac": r_pred / r_allow,
                "amplification": float((1.0 / np.maximum(1.0 - g, 1e-9)).mean()),
                "tip_valley_ratio": float(r_pred / max(radii[1::2].mean(), 1e-9)),
                "max_abs_latent": float(np.abs(bundle.scaler.denorm(x0)).max()),
                "raw_max_gauge": float(raw_g.max()),
                "raw_min_margin_px": float(raw_margins.min()),
                "raw_scale_frac": float(raw_radii[0::2].mean()) / r_allow,
                "raw_rmse_px": sm_raw["rmse_px"],
                "gauge_shift_px": float(np.linalg.norm(star - raw, axis=1).mean()),
                "rmse_px": sm["rmse_px"],
                "rmse_aligned_px": sm["rmse_after_alignment_px"],
                "aligned_scale": sm["aligned_scale"],
                "rotation_deg": sm["rotation_deg"],
                "rmse_shift_px": sm["rmse_best_shift_px"],
            }
        )

    return {
        "index": int(index),
        "steps": steps,
        "cond_delay": int(cond_delay),
        "stars": np.stack(stars),  # (steps, 10, 2) — after F_P
        "raws": np.stack(raws),    # (steps, 10, 2) — model output, F_P NOT applied
        "timesteps": np.asarray(times, dtype=np.int64),
        "rows": rows,
        "polygon": ctx.polygons[0],
        "oracle": oracle,
        "oracle_latent": np.asarray(arrays["latent_vertices"][index], dtype=np.float64),
        "halfspaces": hs,
        # alpha = 1 star: the largest star of the same angular profile, touches the walls
        "oracle_limit": center + (oracle - center) / max(alpha, 1e-9),
        "center": center,
        "alpha": alpha,
        "edge_count": int(arrays["edge_count"][index]),
        "r_gt": r_gt,
        "r_allow": r_allow,
    }


# ----------------------------------------------------------------------- figures


def _star_axis(ax, polygon, *, lw=1.2) -> None:
    from matplotlib.patches import Polygon as MplPolygon

    ax.add_patch(
        MplPolygon(polygon, closed=True, facecolor=POLY_FILL, edgecolor=POLY_EDGE,
                   linewidth=lw, zorder=1)
    )
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#bbbbbb")


def figure_step_grid(traces: list[dict], key_steps: np.ndarray, path: Path) -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    n, k = len(traces), len(key_steps)
    fig, axes = plt.subplots(n, k, figsize=(2.05 * k, 2.35 * n), squeeze=False)
    fig.patch.set_facecolor("white")
    for r, trace in enumerate(traces):
        polygon = trace["polygon"]
        pad = 0.18 * float(np.ptp(polygon, axis=0).max())
        lo = polygon.min(axis=0) - pad
        hi = polygon.max(axis=0) + pad
        for c, step in enumerate(key_steps):
            ax = axes[r, c]
            _star_axis(ax, polygon)
            star = trace["stars"][step]
            row = trace["rows"][step]
            ax.plot(*closed(trace["oracle_limit"]).T, color=LIMIT_COLOR, ls=":", lw=1.0, alpha=0.85,
                    zorder=2)
            ax.plot(*closed(trace["oracle"]).T, color=GT_COLOR, ls="--", lw=1.3, alpha=0.95, zorder=2)
            ax.plot(*closed(star).T, color=STAR_COLOR, lw=1.25, zorder=3)
            ax.scatter(star[:, 0], star[:, 1], s=6, color=STAR_COLOR, zorder=4)
            ax.set_xlim(lo[0], hi[0])
            ax.set_ylim(lo[1], hi[1])
            tag = "no-P · " if step < trace["cond_delay"] else ""
            ax.set_title(
                f"{tag}step {step} · t={row['t']}\n"
                f"g={row['max_gauge']:.2f}  margin={row['min_margin_px']:.1f}px\n"
                f"R/R$_{{allow}}$={row['scale_frac']:.2f}  rmse={row['rmse_px']:.1f}px",
                fontsize=6.4, pad=2.2,
            )
            if c == 0:
                ax.set_ylabel(
                    f"#{trace['index']} (m={trace['edge_count']})\n"
                    f"R$_{{allow}}$={trace['r_allow']:.0f}px  α={trace['alpha']:.2f}",
                    fontsize=6.6,
                )
    delay = int(traces[0].get("cond_delay", 0))
    note = (
        f"; the first {delay} steps were sampled WITHOUT the polygon condition (cond-delay={delay})"
        if delay
        else ""
    )
    fig.suptitle(
        f"Gauge DDIM, one shot per transition, zoomed per row to the polygon{note}",
        fontsize=8.5, y=0.995,
    )
    fig.legend(
        handles=[
            Line2D([], [], color=STAR_COLOR, lw=1.25, marker="o", ms=2.5,
                   label="red: this step's one-shot x̂0, decoded through F_P"),
            Line2D([], [], color=GT_COLOR, ls="--", lw=1.3, label="green dashed: ground-truth star"),
            Line2D([], [], color=LIMIT_COLOR, ls=":", lw=1.1,
                   label="grey dotted: α=1 limit (largest star of this shape, touches the walls)"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, 0.968), ncol=2, fontsize=7.4, frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def figure_step_grid_latent(traces: list[dict], key_steps: np.ndarray, path: Path) -> Path:
    """Same per-step panels, but showing x̂0 BEFORE F_P (the space the model actually predicts)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon as MplPolygon

    n, k = len(traces), len(key_steps)
    fig, axes = plt.subplots(n, k, figsize=(2.05 * k, 2.35 * n), squeeze=False)
    fig.patch.set_facecolor("white")
    for r, trace in enumerate(traces):
        polygon = trace["polygon"]
        shown = np.concatenate([trace["raws"][key_steps], trace["oracle_latent"][None]]).reshape(-1, 2)
        pad = 0.06 * float(np.ptp(shown, axis=0).max())
        lo = np.minimum(polygon.min(axis=0), shown.min(axis=0)) - pad
        hi = np.maximum(polygon.max(axis=0), shown.max(axis=0)) + pad
        for c, step in enumerate(key_steps):
            ax = axes[r, c]
            ax.add_patch(MplPolygon(polygon, closed=True, fill=False, edgecolor=POLY_EDGE, lw=1.1,
                                    zorder=1))
            ax.plot(*closed(trace["oracle_latent"]).T, color=GT_COLOR, ls="--", lw=1.15, zorder=2)
            raw = trace["raws"][step]
            ax.plot(*closed(raw).T, color=RAW_COLOR, lw=1.2, zorder=3)
            ax.scatter(raw[:, 0], raw[:, 1], s=5, color=RAW_COLOR, zorder=4)
            ax.set_xlim(lo[0], hi[0])
            ax.set_ylim(lo[1], hi[1])
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#bbbbbb")
            row = trace["rows"][step]
            tag = "no-P · " if step < trace["cond_delay"] else ""
            ax.set_title(
                f"{tag}step {step} · t={row['t']}\n"
                f"g={row['raw_max_gauge']:.1f}  margin={row['raw_min_margin_px']:.0f}px\n"
                f"R/R$_{{allow}}$={row['raw_scale_frac']:.2f}  rmse={row['raw_rmse_px']:.0f}px",
                fontsize=6.4, pad=2.2,
            )
            if c == 0:
                ax.set_ylabel(
                    f"#{trace['index']} (m={trace['edge_count']})\nlatent x̂0 (no F_P)",
                    fontsize=6.6,
                )
    delay = int(traces[0].get("cond_delay", 0))
    note = f"; the first {delay} steps were sampled WITHOUT the polygon condition" if delay else ""
    fig.suptitle(
        f"Same one-shot x̂0 as the other grid, but BEFORE F_P (latent / de-standardised){note}",
        fontsize=8.5, y=0.995,
    )
    fig.legend(
        handles=[
            Line2D([], [], color=RAW_COLOR, lw=1.25, marker="o", ms=2.5,
                   label="blue: this step's one-shot x̂0, F_P NOT applied"),
            Line2D([], [], color=GT_COLOR, ls="--", lw=1.2,
                   label="green dashed: ground truth in the same latent space"),
            Line2D([], [], color=POLY_EDGE, lw=1.1,
                   label="dark outline: the polygon P (same scale) — latent stars sit outside it by construction"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, 0.968), ncol=3, fontsize=7.4, frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def _room(trace: dict, step: int) -> float:
    """Pixels the binding vertex may still travel outward along its own ray."""
    star = trace["stars"][step]
    cs = star.mean(axis=0)
    dist = np.maximum(np.linalg.norm(star - cs, axis=1), 1e-9)
    r_wall = np.atleast_1d(trace["halfspaces"].ray_distances((star - cs) / dist[:, None]))
    return float((r_wall - dist).min())


def figure_contraction(traces: list[dict], path: Path, upto: int = 10) -> Path:
    """Steps 0..upto: how much room is left between the predicted star and the walls.

    The amber band is the room the current star may still grow into before its tips touch P:
    the outer edge is the same shape scaled to R_allow, the inner edge is the prediction itself.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    steps = list(range(upto + 1))
    n, cols = len(traces), len(steps)
    fig = plt.figure(figsize=(1.62 * cols, 1.42 * n + 3.1))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(n + 1, cols, height_ratios=[1.0] * n + [2.4], hspace=0.34, wspace=0.10)
    axes = np.empty((n, cols), dtype=object)

    for r, trace in enumerate(traces):
        center = trace["center"]
        alpha = trace["alpha"]
        for c, step in enumerate(steps):
            ax = fig.add_subplot(gs[r, c])
            axes[r, c] = ax
            polygon = trace["polygon"]
            star = trace["stars"][step]
            row = trace["rows"][step]
            hs = trace["halfspaces"]
            cs = star.mean(axis=0)
            dist = np.maximum(np.linalg.norm(star - cs, axis=1), 1e-9)
            r_wall = np.atleast_1d(hs.ray_distances((star - cs) / dist[:, None]))
            limit_scale = float((r_wall / dist).min())
            room = float((r_wall - dist).min())
            ax.fill(*closed(polygon).T, color="#f4f8fc", edgecolor=POLY_EDGE, lw=0.9, zorder=1)
            limit = cs + (star - cs) * limit_scale
            ax.fill(*closed(limit).T, color="#f2b134", alpha=0.46, lw=0, zorder=1.5)
            ax.fill(*closed(star).T, color="#f4f8fc", lw=0, zorder=1.6)
            ax.plot(*closed(limit).T, color="#c07b00", ls="--", lw=0.7, zorder=2)
            ax.plot(*closed(star).T, color=STAR_COLOR, lw=1.15, zorder=3)
            ax.plot(*closed(trace["oracle"]).T, color=GT_COLOR, ls="--", lw=0.85, zorder=2.5)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#bbbbbb")
            lo = polygon.min(axis=0) - 0.06 * float(np.ptp(polygon, axis=0).max())
            hi = polygon.max(axis=0) + 0.06 * float(np.ptp(polygon, axis=0).max())
            ax.set_xlim(lo[0], hi[0])
            ax.set_ylim(lo[1], hi[1])
            tag = "no-P · " if step < trace["cond_delay"] else ""
            if r == 0:
                ax.set_title(f"{tag}step {step}\nt={row['t']}", fontsize=6.8, pad=2.0)
            if c == 0:
                ax.set_ylabel(f"#{trace['index']}\n(m={trace['edge_count']})", fontsize=6.6)
            ax.text(
                0.03, 0.03, f"{room:.1f}px  (x{limit_scale:.2f})",
                transform=ax.transAxes, fontsize=6.6, va="bottom", color="#8a5a00",
                fontweight="bold",
            )

    # ---- bottom: the same quantity as curves
    sub = gs[n, :].subgridspec(1, 3, wspace=0.30)
    panels = [
        (fig.add_subplot(sub[0, 0]), "room left on the binding vertex's ray (px)"),
        (fig.add_subplot(sub[0, 1]), "R / R$_{allow}$  (dotted = target α)"),
        (fig.add_subplot(sub[0, 2]), "1/(1−g): decoded radius factor (solid) · raw max gauge (dotted)"),
    ]
    twin = panels[2][0].twinx()
    for pos, trace in enumerate(traces):
        rows = trace["rows"][: len(steps)]
        color = plt.get_cmap("tab10")(pos % 10)
        label = f"#{trace['index']} (m={trace['edge_count']})"
        panels[0][0].plot(steps, [_room(trace, r_["step"]) for r_ in rows], color=color, lw=1.5,
                          marker="o", ms=2.6, label=label)
        panels[1][0].plot(steps, [r_["scale_frac"] for r_ in rows], color=color, lw=1.5)
        panels[1][0].axhline(trace["alpha"], color=color, ls=":", lw=0.9, alpha=0.8)
        panels[2][0].plot(steps, [r_["amplification"] for r_ in rows], color=color, lw=1.37)
        twin.plot(steps, [r_["raw_max_gauge"] for r_ in rows], color=color, lw=0.85, ls=":",
                  alpha=0.85)
    delay = int(traces[0].get("cond_delay", 0))
    for ax, title in panels:
        ax.set_title(title, fontsize=8.2)
        ax.set_xlabel("DDIM step index", fontsize=7.6)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25, lw=0.6)
        ax.set_xlim(-0.2, len(steps) - 0.8)
        if delay:
            ax.axvspan(-0.5, delay - 0.5, color="#c9c9c9", alpha=0.22, lw=0)
    twin.tick_params(labelsize=6.6, colors="#8a8a8a", length=2)
    twin.spines["right"].set_color("#c4c4c4")
    twin.set_ylabel("raw max gauge (dotted)", fontsize=6.8, color="#8a8a8a")
    if delay:
        for ax, _t in panels:
            ax.axvline(delay - 0.5, color="#444444", lw=1.0, ls=":")
        panels[0][0].annotate("P arrives", xy=(delay - 0.5, panels[0][0].get_ylim()[1]),
                              xytext=(-3, -9), textcoords="offset points", fontsize=6.4,
                              ha="right", va="top", color="#444444")
    panels[0][0].axhline(0.0, color="#b3261e", lw=0.9, ls="--")
    panels[0][0].legend(fontsize=6.4, ncol=2, frameon=False, loc="lower left")
    panels[1][0].axhline(1.0, color="#999999", lw=0.8, ls="--")

    note = f"band = room left before a tip touches P · no-P zone = steps < {delay}" \
        if delay else "band = room left before the tips touch P"
    fig.suptitle(
        f"Constraint budget over the first {len(steps)} steps  —  {note}\n"
        "band edge = same shape grown until its first tip touches P (×scale in brackets); "
        "white = this step's star",
        fontsize=9.4,
    )
    fig.legend(
        handles=[
            Line2D([], [], color="#f2b134", lw=6, alpha=0.55, label="still allowed to grow"),
            Line2D([], [], color=STAR_COLOR, lw=1.3, label="this step's star (after F_P)"),
            Line2D([], [], color="#c07b00", ls="--", lw=0.9,
                   label="same shape scaled to R$_{allow}$ (tips on the walls)"),
            Line2D([], [], color=GT_COLOR, ls="--", lw=0.9, label="ground truth"),
        ],
        loc="lower center", ncol=4, fontsize=7.2, frameon=False, bbox_to_anchor=(0.5, 0.005),
    )
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def figure_constraints(traces: list[dict], path: Path) -> Path:
    """Constraint state per step: left axis = after F_P, right axis = the raw x̂0 (no F_P)."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13.6, 6.6))
    fig.patch.set_facecolor("white")
    panels = [
        ("max_gauge", "raw_max_gauge", "max gauge  g", axes[0, 0], False),
        ("min_margin_px", "raw_min_margin_px", "closest vertex to a wall (px)", axes[0, 1], True),
        ("amplification", None, "mean 1/(1−g)  — radius blow-up factor", axes[0, 2], False),
        ("scale_frac", "raw_scale_frac", "outer radius / allowed radius  R/R$_{allow}$", axes[1, 0], False),
        ("rmse_px", "raw_rmse_px", "vertex RMSE vs GT star (px)", axes[1, 1], True),
        ("gauge_shift_px", None, "‖F$_P$(x̂0) − x̂0‖ per vertex (px)", axes[1, 2], False),
    ]
    twins: dict = {}
    for pos, trace in enumerate(traces):
        rows = trace["rows"]
        x = np.arange(len(rows))
        color = plt.get_cmap("tab10")(pos % 10)
        label = f"#{trace['index']} (m={trace['edge_count']})"
        for key, raw_key, _title, ax, _log in panels:
            if raw_key:
                twin = twins.get(ax) or ax.twinx()
                twins[ax] = twin
                twin.plot(x, [row[raw_key] for row in rows], color=color, lw=0.9, ls=":", alpha=0.8)
            ax.plot(x, [row[key] for row in rows], color=color, lw=1.35, label=label)
        axes[1, 1].plot(x, [row["rmse_aligned_px"] for row in rows], color=color, lw=0.8, ls="--",
                        alpha=0.85)
        best = int(np.argmin([row["rmse_px"] for row in rows]))
        axes[1, 1].plot(best, rows[best]["rmse_px"], marker="v", ms=5.5, color=color,
                        markeredgecolor="white", markeredgewidth=0.4, zorder=5)
        axes[1, 0].axhline(trace["alpha"], color=color, ls=":", lw=0.9, alpha=0.8)

    times = traces[0]["timesteps"]
    delay = int(traces[0].get("cond_delay", 0))
    for key, _raw_key, title, ax, log in panels:
        ax.set_title(title, fontsize=8.6)
        ax.grid(alpha=0.25, lw=0.6)
        ax.set_xlim(0, len(times) - 1)
        if delay:
            ax.axvspan(-0.5, delay - 0.5, color="#c9c9c9", alpha=0.22, lw=0)
        if log:
            ax.set_yscale("log")
        ax.set_xlabel("DDIM step index", fontsize=8)
        ax.tick_params(labelsize=7.5)
        if ax in (axes[0, 0], axes[0, 1], axes[0, 2]):
            top = ax.secondary_xaxis("top", functions=(lambda v: v, lambda v: v))
            ticks = np.linspace(0, len(times) - 1, 6).round().astype(int)
            top.set_xticks(ticks)
            top.set_xticklabels([str(int(times[i])) for i in ticks], fontsize=7)
            top.set_xlabel("noise level t", fontsize=8)
        if key == "scale_frac":
            ax.axhline(1.0, color="#999999", lw=0.8, ls="--")
        twin = twins.get(ax)
        if twin is not None:
            twin.set_xlim(0, len(times) - 1)
            twin.tick_params(labelsize=6.6, colors="#8a8a8a", length=2)
            twin.spines["right"].set_color("#c4c4c4")
            twin.set_ylabel("raw x̂0 (no F_P)", fontsize=6.8, color="#8a8a8a")
    axes[1, 0].text(
        0.40, 0.02, "dashed = 1 (saturated), thin dotted = target α",
        transform=axes[1, 0].transAxes, fontsize=6.8, va="bottom", color="#555555",
    )
    axes[1, 1].text(
        0.40, 0.02, "dashed = after rotation+scale, ▽ = best step",
        transform=axes[1, 1].transAxes, fontsize=6.8, va="bottom", color="#555555",
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(traces), fontsize=7.5, frameon=False)
    title = "Polygon constraint state along the reverse diffusion"
    if delay:
        title += f"  —  shaded: no polygon condition (first {delay} steps)"
    fig.suptitle(title, fontsize=10)
    fig.text(0.5, 0.935,
             "left axis = x̂0 after F_P      ·      right axis (thin dotted) = raw x̂0 before F_P",
             ha="center", fontsize=8, color="#444444")
    fig.tight_layout(rect=(0, 0.045, 1, 0.925))
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def figure_ghost(trace: dict, path: Path) -> Path:
    """All steps of one sample, twice: through F_P (top) and in latent space (bottom)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon as MplPolygon

    polygon = trace["polygon"]
    pad = 0.18 * float(np.ptp(polygon, axis=0).max())
    lo = polygon.min(axis=0) - pad
    hi = polygon.max(axis=0) + pad
    # frame the latent panel on the *converged* predictions: early steps fly off-canvas
    latent = np.concatenate([trace["oracle_latent"], trace["raws"][-1]]).reshape(-1, 2)
    lpad = 0.10 * float(np.ptp(latent, axis=0).max())
    llo = np.minimum(polygon.min(axis=0), latent.min(axis=0)) - lpad
    lhi = np.maximum(polygon.max(axis=0), latent.max(axis=0)) + lpad

    ratio = float(hi[1] - lo[1]) / float(hi[0] - lo[0])
    lratio = float(lhi[1] - llo[1]) / float(lhi[0] - llo[0])
    fig, (ax, axl) = plt.subplots(2, 1, figsize=(5.4, 5.4 * ratio + 5.4 * lratio + 1.1))
    fig.patch.set_facecolor("white")
    ghost = "#5b3f8f"
    bare = "#a89fbe"  # steps sampled without the polygon condition
    delay = int(trace.get("cond_delay", 0))
    t0 = max(int(trace["timesteps"][0]), 1)

    def _fade(i, t):
        return 0.12 + 0.45 * (1.0 - t / t0) if i < delay else 0.10 + 0.55 * (1.0 - t / t0)

    # ---- top: after F_P
    _star_axis(ax, polygon)
    ax.plot(*closed(trace["stars"][0]).T, color="#ff7f0e", lw=1.0, alpha=0.85, zorder=2)
    for i, (star, t) in enumerate(zip(trace["stars"][1:-1], trace["timesteps"][1:-1]), start=1):
        ax.plot(*closed(star).T, color=bare if i < delay else ghost, lw=0.8, alpha=_fade(i, t), zorder=2)
    ax.plot(*closed(trace["oracle_limit"]).T, color=LIMIT_COLOR, ls=":", lw=1.4, zorder=3)
    ax.plot(*closed(trace["oracle"]).T, color=GT_COLOR, ls="--", lw=1.5, zorder=3)
    ax.plot(*closed(trace["stars"][-1]).T, color=STAR_COLOR, lw=2.0, zorder=4)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_box_aspect(float(hi[1] - lo[1]) / float(hi[0] - lo[0]))
    ax.set_title("after F_P: every step's x̂0 pushed into the polygon", fontsize=8.4)

    # ---- bottom: latent (the model's own space)
    axl.add_patch(MplPolygon(polygon, closed=True, fill=False, edgecolor=POLY_EDGE, lw=1.3,
                             zorder=1))
    axl.plot(*closed(trace["raws"][0]).T, color="#ff7f0e", lw=1.0, alpha=0.85, zorder=2)
    for i, (raw, t) in enumerate(zip(trace["raws"][1:-1], trace["timesteps"][1:-1]), start=1):
        axl.plot(*closed(raw).T, color=bare if i < delay else RAW_COLOR, lw=0.8, alpha=_fade(i, t),
                 zorder=2)
    axl.plot(*closed(trace["oracle_latent"]).T, color=GT_COLOR, ls="--", lw=1.5, zorder=3)
    axl.plot(*closed(trace["raws"][-1]).T, color=RAW_COLOR, lw=2.0, zorder=4)
    axl.set_xlim(llo[0], lhi[0])
    axl.set_ylim(llo[1], lhi[1])
    axl.set_box_aspect(float(lhi[1] - llo[1]) / float(lhi[0] - llo[0]))
    axl.set_xticks([])
    axl.set_yticks([])
    for spine in axl.spines.values():
        spine.set_color("#bbbbbb")
    axl.set_title(
        "before F_P: the same x̂0 in latent space (dark outline = P, same scale; "
        "early steps overshoot the frame)",
        fontsize=8.4,
    )

    handles = [
        Line2D([], [], color="#ff7f0e", lw=1.2,
               label="step 0 (t=999)" + (" — no P" if delay else "")),
        Line2D([], [], color=ghost, lw=1.0, alpha=0.45, label="intermediate steps (fade in)"),
        Line2D([], [], color=STAR_COLOR, lw=2.0, label="final x̂0 after F_P"),
        Line2D([], [], color=RAW_COLOR, lw=2.0, label="final x̂0 before F_P (latent)"),
        Line2D([], [], color=GT_COLOR, ls="--", lw=1.5, label="ground truth (both spaces)"),
        Line2D([], [], color=LIMIT_COLOR, ls=":", lw=1.4, label="α=1 limit (touches walls)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=6.6, frameon=False)
    last = trace["rows"][-1]
    suffix = f"  ·  cond-delay={delay}" if delay else ""
    fig.suptitle(
        f"#{trace['index']} (m={trace['edge_count']}, α={trace['alpha']:.2f}) — every step's x̂0{suffix}\n"
        f"final: g={last['max_gauge']:.2f}  margin={last['min_margin_px']:.1f}px  "
        f"R/R$_{{allow}}$={last['scale_frac']:.2f}  rmse={last['rmse_px']:.1f}px  "
        f"|F_P(x̂0)−x̂0|={last['gauge_shift_px']:.0f}px",
        fontsize=7.8,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def write_csv(rows: list[dict], path: Path) -> Path:
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Per-step DDIM trace of the gauge sampler")
    parser.add_argument("--checkpoint", default="auto", help="best.pt path or 'auto'")
    parser.add_argument("--dataset", default="auto", help="test.npz path or 'auto'")
    parser.add_argument("--samples", type=int, default=5, help="how many test samples to draw")
    parser.add_argument("--indices", default="", help="explicit comma-separated indices (overrides --samples)")
    parser.add_argument("--seed", type=int, default=7, help="selection + sampler seed")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument(
        "--cond-delay", type=int, default=0,
        help="sample the first K steps without the polygon condition (0 = fully conditioned)",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--outdir", default="auto", help="'auto' -> outputs/.../step_trace/<stamp>")
    args = parser.parse_args(argv)

    set_seed(args.seed)
    checkpoint = (
        find_default_checkpoint(OUTPUT_DIR / "runs") if args.checkpoint == "auto" else args.checkpoint
    )
    bundle = load_bundle(checkpoint, device=args.device)
    split_path = resolve_dataset(args.dataset)
    split = load_split(split_path)
    device = bundle.device

    rng = np.random.default_rng(args.seed)
    if args.indices.strip():
        indices = [int(v) for v in args.indices.split(",") if v.strip()]
    else:
        indices = [int(v) for v in rng.choice(split.n, size=min(args.samples, split.n), replace=False)]

    outdir = (
        make_run_dir(OUTPUT_DIR / "step_trace", "trace")
        if args.outdir == "auto"
        else Path(args.outdir)
    )
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"checkpoint : {bundle.path}")
    print(f"dataset    : {split_path}")
    print(f"device     : {device}  steps={args.steps}  seed={args.seed}  cond-delay={args.cond_delay}")
    print(f"samples    : {indices}")
    print(f"outdir     : {outdir}")

    traces = []
    for index in indices:
        trace = trace_sample(bundle, split, index, args.steps, args.seed, device, args.cond_delay)
        traces.append(trace)
        first, last = trace["rows"][0], trace["rows"][-1]
        print(
            f"  #{index:4d} (m={trace['edge_count']:2d})  "
            f"step0 g={first['max_gauge']:.2f} R/Ra={first['scale_frac']:.2f} rmse={first['rmse_px']:6.1f} -> "
            f"final g={last['max_gauge']:.2f} margin={last['min_margin_px']:5.1f}px "
            f"R/Ra={last['scale_frac']:.2f} ratio={last['tip_valley_ratio']:.3f} "
            f"rmse={last['rmse_px']:.1f}px aligned={last['rmse_aligned_px']:.1f}px "
            f"rot={last['rotation_deg']:+.0f}deg  "
            f"best={min(row['rmse_px'] for row in trace['rows']):.1f}px@"
            f"{int(np.argmin([row['rmse_px'] for row in trace['rows']]))}"
        )

    rows = [row for trace in traces for row in trace["rows"]]
    write_csv(rows, outdir / "per_step_metrics.csv")
    key_steps = key_steps_for(args.steps, args.cond_delay)
    figure_step_grid(traces, key_steps, outdir / "step_trace_grid.png")
    figure_step_grid_latent(traces, key_steps, outdir / "step_trace_grid_latent.png")
    figure_contraction(traces, outdir / "step_trace_contraction.png", upto=min(10, args.steps - 1))
    figure_constraints(traces, outdir / "step_trace_constraints.png")
    for trace in traces:
        figure_ghost(trace, outdir / f"ghost_{trace['index']:05d}.png")
    np.savez_compressed(
        outdir / "step_stars.npz",
        stars=np.stack([trace["stars"] for trace in traces]),
        raws=np.stack([trace["raws"] for trace in traces]),
        timesteps=traces[0]["timesteps"],
        sample_index=np.asarray([trace["index"] for trace in traces]),
    )

    dump_json(
        {
            "generated_by": "src/gauge_polygon_star/evaluation/step_trace.py",
            "git_sha": git_sha(),
            "environment": python_environment(),
            "checkpoint": str(bundle.path),
            "checkpoint_sha256": sha256_file(bundle.path),
            "checkpoint_epoch": bundle.epoch,
            "checkpoint_val_loss": bundle.val_loss,
            "dataset": str(split_path),
            "split": "test",
            "split_size": split.n,
            "selection_seed": args.seed,
            "indices": indices,
            "steps": args.steps,
            "cond_delay": args.cond_delay,
            "key_steps": key_steps.tolist(),
            "samples": [
                {
                    "index": trace["index"],
                    "edge_count": trace["edge_count"],
                    "alpha": trace["alpha"],
                    "r_gt_px": trace["r_gt"],
                    "r_allow_px": trace["r_allow"],
                    "final": trace["rows"][-1],
                }
                for trace in traces
            ],
            "figures": [
                "step_trace_grid.png",
                "step_trace_grid_latent.png",
                "step_trace_contraction.png",
                "step_trace_constraints.png",
                "ghost_*.png",
            ],
        },
        outdir / "summary.json",
    )
    print(f"wrote  : {outdir}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
