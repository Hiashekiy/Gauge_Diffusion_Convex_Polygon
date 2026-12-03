"""Matplotlib figures for the geometry phase and for the evaluation reports."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Polygon as MplPolygon  # noqa: E402

from ..geometry.polygon import CANVAS_SIZE  # noqa: E402
from ..geometry.star_generator import generate_star  # noqa: E402

STAR_COLOR = "#d62728"
POLY_EDGE = "#1f4e79"
POLY_FILL = "#dbe7f3"


def _save(fig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _poly_patch(poly, **kw):
    return MplPolygon(poly.vertices, closed=True, **kw)


def figure_polygon_gallery(polys: Sequence, path, title: str = "Validated convex polygons") -> Path:
    n = len(polys)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 3.1 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, poly in zip(axes, polys):
        hs = poly.to_halfspaces()
        ax.add_patch(_poly_patch(poly, facecolor=POLY_FILL, edgecolor=POLY_EDGE, lw=1.6))
        ax.add_patch(Circle(hs.center, hs.inradius, fill=False, ls="--", lw=1.0, color="#2ca02c"))
        ax.plot(*hs.center, "o", color="#2ca02c", ms=3.5)
        for j in range(hs.m):
            a = poly.vertices[j]
            b = poly.vertices[(j + 1) % hs.m]
            mid = 0.5 * (a + b)
            ax.arrow(mid[0], mid[1], 6 * hs.normals[j, 0], 6 * hs.normals[j, 1],
                     head_width=1.6, color="#888888", lw=0.6, length_includes_head=True)
        ax.set_title(
            f"m={poly.m}  r_in={hs.inradius:.1f}  AR={poly.meta.get('aspect_ratio', float('nan')):.2f}",
            fontsize=8,
        )
        ax.set_xlim(-4, CANVAS_SIZE + 4)
        ax.set_ylim(-4, CANVAS_SIZE + 4)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return _save(fig, path)


def figure_gauge_field(poly, path, grid: int = 260) -> Path:
    """Gauge level sets and the deformation induced by the forward map F_P."""
    hs = poly.to_halfspaces()
    gauge = poly.to_gauge()
    lo = poly.vertices.min(axis=0) - 25
    hi = poly.vertices.max(axis=0) + 25
    xs = np.linspace(lo[0], hi[0], grid)
    ys = np.linspace(lo[1], hi[1], grid)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    g = np.asarray(gauge.gauge_points(pts)).reshape(gx.shape)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    ax = axes[0]
    levels = [0.05, 0.15, 0.3, 0.5, 0.7, 0.9, 1.0, 1.5, 2.5, 5.0, 20.0]
    cs = ax.contour(gx, gy, g, levels=levels, cmap="viridis", linewidths=1.1)
    ax.clabel(cs, inline=True, fontsize=7, fmt="%.2f")
    ax.add_patch(_poly_patch(poly, facecolor="none", edgecolor="black", lw=2.0))
    ax.plot(*hs.center, "o", color=STAR_COLOR, ms=5)
    ax.set_title("gauge function  g_P(x-c)  (level 1 = polygon boundary)", fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])

    ax = axes[1]
    # forward map applied to a regular lattice
    n = 21
    lx = np.linspace(lo[0], hi[0], n)
    ly = np.linspace(lo[1], hi[1], n)
    for val in ly:
        line = np.stack([lx, np.full_like(lx, val)], axis=1)
        img = gauge.forward(line)
        ax.plot(img[:, 0], img[:, 1], color="#1f77b4", lw=0.5, alpha=0.8)
    for val in lx:
        line = np.stack([np.full_like(ly, val), ly], axis=1)
        img = gauge.forward(line)
        ax.plot(img[:, 0], img[:, 1], color="#1f77b4", lw=0.5, alpha=0.8)
    ax.add_patch(_poly_patch(poly, facecolor=POLY_FILL, edgecolor="black", lw=2.0, alpha=0.45, zorder=0))
    ax.plot(*gauge.center, "o", color=STAR_COLOR, ms=5)
    ax.set_title("image of a regular lattice under F_P(z) = c + (z-c)/(1+g)", fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    fig.tight_layout()
    return _save(fig, path)


def figure_star_gallery(polys: Sequence, path, alpha_theta=None, n: int = 12) -> Path:
    polys = list(polys)
    n = min(n, len(polys))
    idx = np.linspace(0, len(polys) - 1, n).astype(int)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 3.1 * rows))
    axes = np.atleast_1d(axes).ravel()
    rng = np.random.default_rng(0)
    for ax, i in zip(axes, idx):
        poly = polys[i]
        gauge = poly.to_gauge()
        if alpha_theta is not None and i < len(alpha_theta):
            theta, alpha = float(alpha_theta[i][0]), float(alpha_theta[i][1])
        else:
            theta, alpha = float(rng.uniform(0, 2 * np.pi)), float(rng.uniform(0.55, 0.85))
        star = generate_star(gauge, theta, alpha, min_radius=0.0)
        ax.add_patch(_poly_patch(poly, facecolor=POLY_FILL, edgecolor=POLY_EDGE, lw=1.4))
        ax.add_patch(MplPolygon(star.vertices, closed=True, facecolor=STAR_COLOR,
                                edgecolor=STAR_COLOR, alpha=0.35, lw=1.4))
        ax.plot(*np.vstack([star.vertices, star.vertices[:1]]).T, "-", color=STAR_COLOR, lw=1.2)
        ax.plot(*star.vertices[0::2].T, "o", ms=2.5, color=STAR_COLOR)
        ax.plot(*star.vertices[1::2].T, "s", ms=2.0, color="#ff7f0e")
        ax.set_title(f"m={poly.m} θ={np.rad2deg(theta):.0f}° α={alpha:.2f} R={star.outer_radius:.1f}",
                     fontsize=7.5)
        ax.set_xlim(0, CANVAS_SIZE)
        ax.set_ylim(0, CANVAS_SIZE)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("Target pentagrams (outer tips = circles, inner notches = squares)", fontsize=11)
    fig.tight_layout()
    return _save(fig, path)


def figure_jacobian_check(scatter: np.ndarray, path) -> Path:
    """Analytic vs central-difference Jacobian entries."""
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.4))
    names = ["J11", "J12", "J21", "J22"]
    for k in range(4):
        ax = axes[k]
        a = scatter[:, k]
        n = scatter[:, 4 + k]
        lim = [min(a.min(), n.min()), max(a.max(), n.max())]
        ax.plot(lim, lim, "k--", lw=0.8)
        ax.plot(a, n, ".", ms=1.2, alpha=0.35, color="#1f77b4")
        rel = np.abs(n - a) / np.maximum(np.abs(a), 1e-12)
        ax.set_title(f"{names[k]}  max rel err {rel.max():.1e}", fontsize=8)
        ax.set_xlabel("analytic", fontsize=7)
        ax.set_ylabel("finite difference", fontsize=7)
        ax.tick_params(labelsize=6)
    ax = axes[4]
    det_a = scatter[:, 0] * scatter[:, 3] - scatter[:, 1] * scatter[:, 2]
    ax.plot(np.abs(det_a), ".", ms=1.2, alpha=0.35, color="#2ca02c")
    ax.set_title("|det J_F| (analytic)", fontsize=8)
    ax.tick_params(labelsize=6)
    fig.tight_layout()
    return _save(fig, path)


# --------------------------------------------------------------------------
# dataset figures
# --------------------------------------------------------------------------
def figure_dataset_grid(records: Sequence[dict], path, n: int = 500, cols: int = 25) -> Path:
    """Compact grid of ``n`` dataset samples (polygon + star)."""
    n = min(n, len(records))
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 0.62, rows * 0.62))
    axes = np.atleast_1d(axes).ravel()
    for ax, rec in zip(axes, records[:n]):
        ax.add_patch(MplPolygon(rec["polygon"], closed=True, facecolor="#eef3f8",
                                edgecolor=POLY_EDGE, lw=0.7))
        sv = rec["star"]
        ax.add_patch(MplPolygon(sv, closed=True, facecolor=STAR_COLOR, edgecolor=STAR_COLOR,
                                alpha=0.55, lw=0.5))
        ax.set_xlim(0, CANVAS_SIZE)
        ax.set_ylim(0, CANVAS_SIZE)
        ax.set_xticks([])
        ax.set_yticks([])
        param = ax.spines
        for sp in param.values():
            sp.set_linewidth(0.4)
    for ax in axes[n:]:
        ax.axis("off")
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    fig.suptitle(f"{n} dataset samples (polygon + target pentagram)", fontsize=9)
    return _save(fig, path)


def figure_histograms(arrays: dict[str, np.ndarray], path, title: str = "") -> Path:
    keys = [k for k, v in arrays.items() if np.asarray(v).size]
    cols = min(3, len(keys))
    rows = int(np.ceil(len(keys) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 2.8 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, k in zip(axes, keys):
        v = np.asarray(arrays[k], dtype=float).ravel()
        v = v[np.isfinite(v)]
        ax.hist(v, bins=60, color="#4c72b0")
        ax.set_title(f"{k}  (n={v.size}, min={v.min():.3g}, max={v.max():.3g})", fontsize=8)
        ax.tick_params(labelsize=6)
    for ax in axes[len(keys):]:
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return _save(fig, path)


# --------------------------------------------------------------------------
# prediction figures
# --------------------------------------------------------------------------
def figure_prediction_grid(cases: Sequence[dict], path, title: str = "", cols: int = 6) -> Path:
    """Each ``case`` = {polygon, gt, pred, label, violations}."""
    n = len(cases)
    cols = min(cols, n) if n else 1
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.35 * cols, 2.55 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, case in zip(axes, cases):
        ax.add_patch(MplPolygon(case["polygon"], closed=True, facecolor="#f2f5f9",
                                edgecolor=POLY_EDGE, lw=1.0))
        if case.get("gt") is not None:
            ax.plot(*np.vstack([case["gt"], case["gt"][:1]]).T, "-", color="#2ca02c", lw=1.0,
                    alpha=0.9, label="oracle")
        if case.get("pred") is not None:
            p = case["pred"]
            ax.plot(*np.vstack([p, p[:1]]).T, "-", color=STAR_COLOR, lw=1.0, label="model")
            ax.plot(*p.T, ".", ms=1.6, color=STAR_COLOR)
            out = case.get("violating")
            if out is not None and np.any(out):
                ax.plot(*p[out].T, "x", ms=5, color="black", mew=1.2)
        ax.set_xlim(0, CANVAS_SIZE)
        ax.set_ylim(0, CANVAS_SIZE)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(case.get("label", ""), fontsize=7)
    for ax in axes[n:]:
        ax.axis("off")
    handles = [plt.Line2D([], [], color="#2ca02c", label="oracle star"),
               plt.Line2D([], [], color=STAR_COLOR, label="model star"),
               plt.Line2D([], [], color="black", marker="x", ls="none", label="outside P")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    return _save(fig, path)


def figure_training_curves(histories: dict[str, Sequence[dict]], path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for method, hists in histories.items():
        for i, hist in enumerate(hists):
            ep = [h["epoch"] for h in hist]
            axes[0].plot(ep, [h["train_loss"] for h in hist], lw=0.9,
                         label=method if i == 0 else None, alpha=0.85)
            axes[1].plot(ep, [h["val_loss"] for h in hist], lw=0.9,
                         label=method if i == 0 else None, alpha=0.85)
    for ax, name in zip(axes, ("train MSE", "validation MSE")):
        ax.set_xlabel("epoch")
        ax.set_ylabel(name)
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, ncol=2)
    fig.suptitle("training curves (one line per seed)", fontsize=10)
    fig.tight_layout()
    return _save(fig, path)


def figure_metric_bars(summary: Sequence[dict], path, metrics: Sequence[str],
                       title: str = "") -> Path:
    # unique methods, in first-appearance order (one bar per method, seeds averaged)
    methods = list(dict.fromkeys(s["method"] for s in summary))
    palette = {"raw": "#8c8c8c", "raw_projection": "#4c72b0", "gauge": STAR_COLOR}
    cols = min(3, len(metrics))
    rows = int(np.ceil(len(metrics) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 3.0 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, metric in zip(axes, metrics):
        vals = [np.nanmean([s[metric] for s in summary if s["method"] == m]) for m in methods]
        errs = [np.nanstd([s[metric] for s in summary if s["method"] == m]) for m in methods]
        ax.bar(range(len(methods)), vals, yerr=errs,
               color=[palette.get(m, "#4c72b0") for m in methods])
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=12, fontsize=7)
        ax.set_title(metric, fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(labelsize=6)
    for ax in axes[len(metrics):]:
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return _save(fig, path)


METHOD_COLORS = {"gauge": "#d62728", "raw": "#1f77b4", "raw_projection": "#ff7f0e"}
METHOD_NAMES = {"gauge": "Gauge Diffusion", "raw": "Raw DDPM",
                "raw_projection": "Raw DDPM + Projection"}


def figure_method_overlay(cases: Sequence[dict], path, title: str = "", cols: int = 6) -> Path:
    """One panel per polygon with the oracle and all method curves overlaid.

    ``case`` = {polygon, gt, curves: {method: (10,2)}, outside: {method: bool[10]}, label}
    """
    n = len(cases)
    cols = min(cols, max(n, 1))
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.45 * cols, 2.65 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, case in zip(axes, cases):
        ax.add_patch(MplPolygon(case["polygon"], closed=True, facecolor="#f2f5f9",
                                edgecolor=POLY_EDGE, lw=1.0))
        gt = case["gt"]
        if gt is not None:
            ax.plot(*np.vstack([gt, gt[:1]]).T, "-", color="#2ca02c", lw=1.7, label="oracle")
        for method, verts in case.get("curves", {}).items():
            v = np.asarray(verts)
            ax.plot(*np.vstack([v, v[:1]]).T, "-", color=METHOD_COLORS.get(method, "k"),
                    lw=0.95, alpha=0.95, label=METHOD_NAMES.get(method, method))
            out = case.get("outside", {}).get(method)
            if out is not None and np.any(out):
                ax.plot(*v[out].T, "x", ms=4.5, mew=1.2, color=METHOD_COLORS.get(method, "k"))
        ax.set_xlim(0, CANVAS_SIZE)
        ax.set_ylim(0, CANVAS_SIZE)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(case.get("label", ""), fontsize=7)
    for ax in axes[n:]:
        ax.axis("off")
    handles = [plt.Line2D([], [], color="#2ca02c", lw=1.7, label="oracle (analytic)")]
    handles += [plt.Line2D([], [], color=METHOD_COLORS[m], lw=1.0, label=METHOD_NAMES[m])
                for m in ("gauge", "raw", "raw_projection")]
    handles.append(plt.Line2D([], [], color="k", marker="x", ls="none", label="vertex outside P"))
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8, frameon=False)
    if title:
        fig.suptitle(title, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    return _save(fig, path)


def figure_stress_curves(rows: Sequence[dict], path, title: str = "") -> Path:
    """Violation rate / shape error / wall clearance as the star approaches the wall."""
    alphas = sorted({r["alpha"] for r in rows})
    methods = [m for m in ("raw", "raw_projection", "gauge") if any(r["method"] == m for r in rows)]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.4))

    def series(method, key):
        out = []
        for a in alphas:
            vals = [r.get(key) for r in rows if r["method"] == method and r["alpha"] == a]
            vals = [v for v in vals if v is not None]
            out.append(float(np.nanmean(vals)) if vals else np.nan)
        return out

    ax = axes[0]
    for m in methods:
        ax.plot(alphas, [100 * v for v in series(m, "violation_rate")], marker="o", ms=3.5,
                color=METHOD_COLORS[m], label=METHOD_NAMES[m])
    ax.set_ylabel("% samples with any vertex outside P")
    ax.set_title("safety vs alpha", fontsize=9)

    ax = axes[1]
    for m in methods:
        ax.plot(alphas, series(m, "rmse_px"), marker="o", ms=3.5, color=METHOD_COLORS[m])
    ax.set_ylabel("RMSE vs oracle (px)")
    ax.set_title("shape error vs alpha", fontsize=9)

    ax = axes[2]
    for m in methods:
        ax.plot(alphas, series(m, "median_min_margin_px"), marker="o", ms=3.5,
                color=METHOD_COLORS[m])
    ax.set_ylabel("median min wall clearance (px)")
    ax.set_title("distance to the wall", fontsize=9)

    ax = axes[3]
    proj = [r for r in rows if r["method"] == "projection_effect"]
    if proj:
        def proj_series(key):
            return [next((r[key] for r in proj if r["alpha"] == a), np.nan) for a in alphas]

        ax.plot(alphas, proj_series("mean_max_projection_px"), marker="o", ms=3.5,
                color="#ff7f0e", label="mean over samples")
        ax.plot(alphas, proj_series("max_projection_px"), marker="s", ms=3.0, ls="--",
                color="#8c564b", label="worst sample")
        ax.set_yscale("symlog", linthresh=0.1)
        ax.legend(fontsize=7)
    ax.set_ylabel("displacement applied by projection (px)")
    ax.set_title("post-hoc projection displacement", fontsize=9)

    for ax in axes:
        ax.set_xlabel("alpha (1.0 = touching the wall)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return _save(fig, path)


def figure_error_analysis(rows: Sequence[dict], path, title: str = "") -> Path:
    """Error histogram, wall clearance and error vs latent amplification."""
    rmse = np.array([r["rmse_px"] for r in rows])
    margin = np.array([r["min_margin_px"] for r in rows])
    amp = np.array([r["mean_amplification"] for r in rows])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    ax = axes[0]
    ax.hist(rmse, bins=50, color=STAR_COLOR, alpha=0.85)
    ax.axvline(np.median(rmse), color="k", ls="--", lw=1, label=f"median {np.median(rmse):.2f} px")
    ax.axvline(np.mean(rmse), color="k", ls=":", lw=1, label=f"mean {np.mean(rmse):.2f} px")
    ax.set_xlabel("per-sample RMSE vs oracle (px)")
    ax.set_ylabel("count")
    ax.set_title(f"shape error (n={len(rmse)})", fontsize=9)
    ax.legend(fontsize=7)

    ax = axes[1]
    ax.hist(margin, bins=50, color="#2ca02c", alpha=0.85)
    ax.axvline(0.0, color="k", lw=1.2)
    ax.set_xlabel("min wall clearance of the 10 predicted vertices (px)")
    ax.set_title(f"strictly inside P: min = {margin.min():.2f} px", fontsize=9)

    ax = axes[2]
    ax.plot(amp, rmse, ".", ms=2, alpha=0.35, color=STAR_COLOR)
    ax.set_xscale("log")
    ax.set_xlabel("mean latent amplification 1/(1-g) at the target")
    ax.set_ylabel("RMSE (px)")
    if len(amp) > 10:
        c = float(np.corrcoef(np.log(amp), rmse)[0, 1])
        ax.set_title(f"error grows with latent amplification (corr {c:.2f})", fontsize=9)
    ax.grid(alpha=0.3)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return _save(fig, path)


def figure_latent_grid(items: Sequence[dict], path, title: str = "",
                       n_rays: int = 24, n_radial: int = 8) -> Path:
    """Physical polygon vs its image under F_P^{-1} (why the latent space is stiff).

    ``items`` = [{poly, gauge, star_latent}] — one column per polygon.
    """
    n = len(items)
    fig, axes = plt.subplots(2, n, figsize=(3.0 * n, 6.0))
    axes = np.atleast_2d(axes)
    for j, item in enumerate(items):
        poly, gauge = item["poly"], item["gauge"]
        hs = poly.to_halfspaces()
        th = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)
        dirs = np.stack([np.cos(th), np.sin(th)], axis=1)
        r = hs.ray_distances(dirs)
        ts = np.linspace(0.02, 0.999, n_radial)
        pts = np.concatenate(
            [gauge.center[None, :] + (t * r)[:, None] * dirs for t in ts], axis=0
        )
        ax = axes[0, j]
        ax.add_patch(_poly_patch(poly, facecolor=POLY_FILL, edgecolor=POLY_EDGE, lw=1.2))
        ax.plot(pts[:, 0], pts[:, 1], ".", ms=1.2, color="#1f77b4", alpha=0.6)
        ax.plot(*hs.center, "+", color="#2ca02c", ms=8)
        ax.set_aspect("equal")
        ax.set_xlim(0, CANVAS_SIZE)
        ax.set_ylim(0, CANVAS_SIZE)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"m={poly.m}  r_in={hs.inradius:.1f}px", fontsize=8)

        ax = axes[1, j]
        z = gauge.inverse(pts)
        ax.plot(z[:, 0], z[:, 1], ".", ms=1.2, color=STAR_COLOR, alpha=0.6)
        if item.get("star_latent") is not None:
            sz = np.asarray(item["star_latent"])
            ax.plot(*np.vstack([sz, sz[:1]]).T, "-", color="#2ca02c", lw=1.2)
            ax.plot(*sz.T, "o", ms=3, color="#2ca02c")
        ax.plot(*gauge.center, "+", color="#1f77b4", ms=8)
        ax.set_aspect("equal")
        # symlog keeps the interior structure visible next to the near-wall blow-up
        ax.set_xscale("symlog", linthresh=2.0 * hs.inradius)
        ax.set_yscale("symlog", linthresh=2.0 * hs.inradius)
        ax.set_title(f"latent  |z|max={np.linalg.norm(z, axis=1).max():.0f}", fontsize=8)
        ax.tick_params(labelsize=6)
    axes[0, 0].set_ylabel("inside P (x)", fontsize=8)
    axes[1, 0].set_ylabel("latent z = F_P^{-1}(x)", fontsize=8)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return _save(fig, path)


def figure_run_curve(log_csv: str | Path, path, title: str = "") -> Path:
    """Train/val loss vs epoch from a training CSV."""
    import csv as _csv

    rows = []
    with open(log_csv, "r", encoding="utf-8") as fh:
        for row in _csv.DictReader(fh):
            rows.append({k: float(v) for k, v in row.items()})
    ep = [r["epoch"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(ep, [r["train_loss"] for r in rows], label="train MSE", lw=1.1)
    ax.plot(ep, [r["val_loss"] for r in rows], label="val MSE", lw=1.1)
    best = min(rows, key=lambda r: r["val_loss"])
    ax.plot(best["epoch"], best["val_loss"], "*", ms=11, color="#d62728",
            label=f"best {best['val_loss']:.5f} @ ep {int(best['epoch'])}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("epsilon-prediction MSE")
    ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    if title:
        ax.set_title(title, fontsize=9.5)
    fig.tight_layout()
    return _save(fig, path)


def figure_latent_distribution(latent_pts: np.ndarray, polygons: Iterable, path,
                               n_polygons: int = 12) -> Path:
    """Latent scatter per polygon (shows how the gauge map rescales space)."""
    polys = list(polygons)[:n_polygons]
    cols = 4
    rows = int(np.ceil(len(polys) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.3 * cols, 3.3 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (poly, pts) in zip(axes, zip(polys, latent_pts)):
        ax.plot(pts[:, 0], pts[:, 1], ".", ms=1.5, alpha=0.4, color=STAR_COLOR)
        ax.add_patch(_poly_patch(poly, facecolor="none", edgecolor=POLY_EDGE, lw=1.0))
        ax.set_aspect("equal")
        ax.set_title(f"m={poly.m}  |z|max={np.linalg.norm(pts, axis=1).max():.0f}", fontsize=8)
        ax.tick_params(labelsize=6)
    for ax in axes[len(polys):]:
        ax.axis("off")
    fig.suptitle("latent coordinates z = F_P^{-1}(x) for interior samples", fontsize=10)
    fig.tight_layout()
    return _save(fig, path)


def figure_steps_sweep(results: dict, path, title: str = "") -> Path:
    """results: {(method, metric): {steps: value}} or {(method, metric): [(steps, value)]}."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    for ax, metric in zip(axes, ("shape_rmse_px", "shape_hausdorff_px",
                                 "safety_fraction_samples_any_violation")):
        for method, series in results.items():
            pts = series.get(metric)
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ax.plot(xs, ys, marker="o", ms=3, label=method)
        ax.set_xlabel("DDIM steps")
        ax.set_title(metric, fontsize=9)
        ax.set_xscale("log")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return _save(fig, path)


def figure_amplification_vs_error(rows: Sequence[dict], path) -> Path:
    """Per-sample latent amplification 1/(1-g) vs achieved shape error."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, key, label in (
        (axes[0], "mean_amplification", "mean 1/(1-g) over the 10 star vertices"),
        (axes[1], "mean_condition_number", "mean cond(J_{F^-1})"),
    ):
        for method, colour in (("gauge", "#d62728"), ("raw", "#4c72b0"),
                               ("raw_projection", "#8c8c8c")):
            xs = [r[key] for r in rows if r["method"] == method]
            ys = [r["rmse_px"] for r in rows if r["method"] == method]
            if xs:
                ax.plot(xs, ys, ".", ms=2, alpha=0.4, color=colour, label=method)
        ax.set_xlabel(label, fontsize=8)
        ax.set_ylabel("per-sample RMSE (px)", fontsize=8)
        ax.set_xscale("log")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    return _save(fig, path)
