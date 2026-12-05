"""Per-sample and contact-sheet rendering for the pilot."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from .pse_adapter import EllipseChain
from .regions import RegionSet


def _setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse, Polygon

    return matplotlib, plt, Ellipse, Polygon


def render_sample(
    path: Path,
    blocked: np.ndarray,
    resolution_m: float,
    raw_xy: np.ndarray,
    trajectory: np.ndarray,
    chain: EllipseChain,
    regions: RegionSet,
    start_xy: np.ndarray,
    goal_xy: np.ndarray,
    title_lines: Sequence[str],
    repair_points: Optional[Iterable[int]] = None,
    dpi: int = 110,
) -> None:
    """Grey occupancy, dashed raw path, blue ellipses, regions, red optimised GT."""

    _matplotlib, plt, Ellipse, Polygon = _setup_matplotlib()
    h, w = blocked.shape
    extent = (-0.5 * resolution_m, (w - 0.5) * resolution_m,
              (h - 0.5) * resolution_m, -0.5 * resolution_m)

    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    ax.imshow(blocked, cmap="Greys", vmin=0, vmax=1, extent=extent, interpolation="nearest")
    for i in range(len(regions)):
        verts = regions.vertices[i]
        if verts.shape[0] >= 3:
            ax.add_patch(
                Polygon(verts, closed=True, facecolor="#2b7bba", alpha=0.10,
                        edgecolor="#2b7bba", linewidth=0.4)
            )
    for i in range(len(chain)):
        a, b = float(chain.a[i]), float(chain.b[i])
        ang = math.degrees(float(chain.theta[i]))
        ax.add_patch(
            Ellipse((chain.centres[i, 0], chain.centres[i, 1]), 2 * a, 2 * b, angle=ang,
                    fill=False, edgecolor="#1f6fb2", linewidth=0.9, alpha=0.9)
        )
    if repair_points:
        idx = np.asarray(list(repair_points), dtype=int)
        idx = idx[(idx >= 0) & (idx < chain.centres.shape[0])]
        if idx.size:
            ax.scatter(chain.centres[idx, 0], chain.centres[idx, 1], s=42, marker="x",
                       color="#8e44ad", linewidths=1.4, zorder=6, label="repaired")
    ax.plot(raw_xy[:, 0], raw_xy[:, 1], "--", color="#17becf", linewidth=1.6,
            label="raw A* path")
    ax.plot(trajectory[:, 0], trajectory[:, 1], "-", color="#d62728", linewidth=2.0,
            label="optimised GT")
    ax.scatter(*start_xy, s=46, c="#2ca02c", zorder=7, label="start")
    ax.scatter(*goal_xy, s=46, c="#d62728", marker="*", zorder=7, label="goal")
    ax.scatter(trajectory[0, 0], trajectory[0, 1], s=26, facecolors="none",
               edgecolors="#2ca02c", zorder=8)
    ax.scatter(trajectory[-1, 0], trajectory[-1, 1], s=26, facecolors="none",
               edgecolors="#d62728", zorder=8)
    ax.set_aspect("equal")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_title("\n".join(title_lines), fontsize=7.5, loc="left")
    ax.legend(loc="upper right", fontsize=6, framealpha=0.85)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def render_contact_sheet(path: Path, images: Sequence[Path], columns: int = 4, dpi: int = 80) -> None:
    """Tile per-sample images into one overview figure."""

    _matplotlib, plt, _Ellipse, _Polygon = _setup_matplotlib()
    images = [Path(p) for p in images if Path(p).is_file()]
    if not images:
        return
    import matplotlib.image as mpimg

    rows = int(math.ceil(len(images) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(3.4 * columns, 3.4 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, img in zip(axes, images):
        ax.imshow(mpimg.imread(img))
        ax.set_title(img.parent.name, fontsize=5)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
