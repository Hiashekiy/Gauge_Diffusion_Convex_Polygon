"""The three comparison methods (spec 4.4).

    raw             : DDPM trained on physical coordinates Q, no safety handling
    raw_projection  : the *same* raw DDPM, each predicted vertex projected exactly
                      onto P at sampling time (post-hoc baseline only)
    gauge           : DDPM trained on inverse-mapped latent coordinates, every
                      predicted vertex mapped back with F_P
    gauge_time_varying : same latent state and same decode as @@gauge@@, but the map used
                      inside the reverse process is the expansion family
                      @@F_{P,lambda_t}@@ with a calibrated schedule, and the denoiser
                      also sees the progress @@r_t@@ as an extra conditioning

``raw`` and ``raw_projection`` share one trained checkpoint: projection is a
post-processing step, so their training budget is identical by construction.
Projection is never mixed into the gauge method.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..data.dataset import SplitData
from ..geometry.gauge import Gauge
from ..geometry.halfspace import Halfspaces
from ..geometry.polygon import CANVAS_SIZE, project_points_to_polygon
from ..models.normalization import CoordScaler

METHODS = ("raw", "raw_projection", "gauge", "gauge_time_varying")
TRAINED_METHODS = ("raw", "gauge", "gauge_time_varying")  # need their own checkpoint
# methods whose diffusion variable is the inverse-mapped latent; they share the target
LATENT_METHODS = ("gauge", "gauge_time_varying")

METHOD_LABELS = {
    "raw": "Raw DDPM",
    "raw_projection": "Raw DDPM + Projection",
    "gauge": "Gauge Diffusion",
    "gauge_time_varying": "Time-Varying Gauge Diffusion",
}


def trained_method(method: str) -> str:
    """Checkpoint family used by ``method``."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}, expected one of {METHODS}")
    return "raw" if method in ("raw", "raw_projection") else method


def uses_latent_target(method: str) -> bool:
    """True when the diffusion variable is the inverse-mapped latent (not physical stars)."""
    return trained_method(method) in LATENT_METHODS


def check_decode_method(bundle_method: str, requested: str | None) -> str:
    """Resolve the decode method, refusing to decode outside the checkpoint family.

    The reverse process always follows the checkpoint that produced the sample: its
    training method decides whether the diffusion variable is a physical star or an
    inverse-mapped latent.  Decoding with a method from the other family would apply a
    denormalisation to a variable that was never standardised that way, which used to
    happen silently.  raw and raw_projection stay interchangeable because they share one
    checkpoint and projection is post-processing only; the requested spelling is preserved
    so that the projection metrics are still reported.
    """
    trained = trained_method(bundle_method)
    if requested is None:
        return bundle_method
    resolved = trained_method(requested)
    if resolved != trained:
        wanted = "the inverse-mapped latent" if uses_latent_target(trained) else "the physical star"
        got = "an inverse-mapped latent" if uses_latent_target(resolved) else "a physical star"
        raise ValueError(
            f"cannot decode a {bundle_method!r} sample with method {requested!r}: the reverse "
            f"process follows the checkpoint training method {trained!r}, whose diffusion "
            f"variable is {wanted}, but {requested!r} decodes {got} variable"
        )
    return requested


def halfspaces_from_arrays(arrays: dict, i: int, canvas_size: float = CANVAS_SIZE) -> Halfspaces:
    m = int(arrays["edge_count"][i])
    return Halfspaces(
        normals=np.asarray(arrays["halfspace_normals"][i, :m], dtype=np.float64),
        offsets=np.asarray(arrays["halfspace_offsets"][i, :m], dtype=np.float64),
        center=np.asarray(arrays["gauge_center"][i], dtype=np.float64),
        inradius=float(arrays["inradius"][i]),
        canvas_size=canvas_size,
    )


@dataclass
class DecodeContext:
    """Everything needed to push a sampled variable back to physical space."""

    polygons: list[np.ndarray] = field(default_factory=list)
    halfspaces: list[Halfspaces] = field(default_factory=list)

    @classmethod
    def from_split(cls, split: SplitData) -> "DecodeContext":
        arrays = split.arrays
        n = split.n
        polys = [
            np.asarray(arrays["polygon_vertices"][i][: int(arrays["edge_count"][i])], dtype=np.float64)
            for i in range(n)
        ]
        hss = [halfspaces_from_arrays(arrays, i, split.canvas_size) for i in range(n)]
        return cls(polygons=polys, halfspaces=hss)

    @classmethod
    def from_polygon(cls, poly) -> "DecodeContext":
        return cls(polygons=[np.asarray(poly.vertices, dtype=np.float64)],
                   halfspaces=[poly.to_halfspaces()])

    def __len__(self) -> int:
        return len(self.polygons)


def target_from_split(method: str, split: SplitData) -> np.ndarray:
    """Un-standardised diffusion target for each sample, shape (N, 10, 2)."""
    key = "latent_vertices" if uses_latent_target(method) else "star_vertices"
    return np.asarray(split.arrays[key], dtype=np.float64)


def decode(
    method: str,
    z_norm: np.ndarray,  # (N, 10, 2) standardised diffusion variable
    scaler: CoordScaler,
    ctx: DecodeContext,
) -> tuple[np.ndarray, dict]:
    """Map sampled variables back to physical star vertices (canvas px)."""
    z = scaler.denorm(np.asarray(z_norm, dtype=np.float64))
    report: dict = {"method": method, "n_samples": int(z.shape[0])}

    if not uses_latent_target(method):
        stars = z.copy()
        if method == "raw_projection":
            projected = np.empty_like(stars)
            n_moved = 0
            moved_dists: list[np.ndarray] = []
            for i in range(stars.shape[0]):
                pts, inside = project_points_to_polygon(ctx.polygons[i], stars[i], return_inside=True)
                projected[i] = pts
                moved = ~inside
                n_moved += int(moved.sum())
                if np.any(moved):
                    moved_dists.append(np.linalg.norm(pts[moved] - stars[i][moved], axis=1))
            report["n_vertices_projected"] = n_moved
            report["n_vertices_total"] = int(stars.shape[0] * stars.shape[1])
            report["projection_distance_px"] = (
                np.concatenate(moved_dists).tolist() if moved_dists else []
            )
            stars = projected
        return stars, report

    # gauge family: every 2-D vertex decoded separately through the same static F_P
    # (the time-varying method uses lambda = 1 at the final decode as well)
    stars = np.empty_like(z)
    g_after = np.empty(z.shape[:2], dtype=np.float64)
    n_failures = 0
    for i in range(z.shape[0]):
        gauge = Gauge(ctx.halfspaces[i])
        try:
            out = gauge.forward(z[i])
        except FloatingPointError:  # pragma: no cover - the forward map is total
            n_failures += 1
            out = np.repeat(ctx.halfspaces[i].center[None, :], z.shape[1], axis=0)
        stars[i] = out
        g_after[i] = gauge.gauge_points(out)
    report["n_decode_failures"] = n_failures
    report["max_gauge_after_decode"] = float(g_after.max())
    report["max_abs_latent"] = float(np.abs(z).max())
    return stars, report


def encode_stars(method: str, stars: np.ndarray, ctx: DecodeContext, scaler: CoordScaler) -> np.ndarray:
    """Physical star vertices -> standardised diffusion variable."""
    stars = np.asarray(stars, dtype=np.float64)
    if not uses_latent_target(method):
        return scaler.norm(stars)
    out = np.empty_like(stars)
    for i in range(stars.shape[0]):
        out[i] = Gauge(ctx.halfspaces[i]).inverse(stars[i])
    return scaler.norm(out)
