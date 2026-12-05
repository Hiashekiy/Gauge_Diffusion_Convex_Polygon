"""Random pentagram placement inside a convex polygon.

The dataset must not tie the target star to the polygon: given one constraint P
a star may sit anywhere inside it, at any size and any orientation.  This
module turns that into sampler code:

    c     ~ uniform(P)                (rejection sampling over a bounding box)
    theta ~ U(theta_range)
    alpha ~ U(alpha_range)
    R     = alpha * R_max(c, theta)

R_max(c, theta) is the largest pentagram that fits in P at centre c and
orientation theta, so a star never leaves P by construction and 'alpha' keeps
its original meaning: the fraction of the largest star that fits.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .gauge import Gauge
from .halfspace import Halfspaces
from .polygon import CANVAS_SIZE
from .star_generator import StarGenerationError, StarTarget, generate_star

DEFAULT_THETA_RANGE: tuple[float, float] = (0.0, 2.0 * np.pi)
DEFAULT_ALPHA_RANGE: tuple[float, float] = (0.25, 0.85)


@dataclass(frozen=True)
class StarPlacementSpec:
    """Sampling ranges for a star placed at a random interior point of P."""

    theta_range: tuple[float, float] = DEFAULT_THETA_RANGE
    alpha_range: tuple[float, float] = DEFAULT_ALPHA_RANGE
    min_radius: float = 4.0
    canvas_size: float = CANVAS_SIZE
    max_center_tries: int = 128
    max_attempts: int = 32

    def __post_init__(self) -> None:
        lo, hi = self.alpha_range
        if not (0.0 < lo <= hi < 1.0):
            raise ValueError(f"alpha_range must satisfy 0 < lo <= hi < 1, got {self.alpha_range}")
        lo, hi = self.theta_range
        if not hi > lo:
            raise ValueError(f"theta_range must be increasing, got {self.theta_range}")
        if self.min_radius < 0.0:
            raise ValueError(f"min_radius must be >= 0, got {self.min_radius}")
        if self.max_center_tries < 1 or self.max_attempts < 1:
            raise ValueError("max_center_tries and max_attempts must be >= 1")


def sample_interior_point(
    rng: np.random.Generator,
    hs: Halfspaces,
    *,
    min_clearance: float = 0.0,
    bbox: np.ndarray | None = None,
    canvas_size: float = CANVAS_SIZE,
    max_tries: int = 128,
) -> np.ndarray | None:
    """Uniform sample of a point of P whose distance to every face is >= min_clearance.

    Returns None when no acceptable point was found within 'max_tries' draws.
    """
    if bbox is None:
        lo = np.zeros(2, dtype=np.float64)
        hi = np.full(2, float(canvas_size), dtype=np.float64)
    else:
        b = np.asarray(bbox, dtype=np.float64).reshape(2, 2)
        lo, hi = b[0], b[1]
    for _ in range(int(max_tries)):
        p = rng.uniform(lo, hi)
        if float(np.min(hs.signed_margins(p))) >= min_clearance:
            return p
    return None


def sample_star(
    rng: np.random.Generator,
    gauge: Gauge,
    spec: StarPlacementSpec | None = None,
    *,
    bbox: np.ndarray | None = None,
    center: np.ndarray | None = None,
) -> StarTarget:
    """Draw one star inside P at a random centre, size fraction and orientation.

    'center' fixes the placement (used by tests and by callers that already
    know where the star belongs); otherwise the centre is sampled uniformly.
    """
    spec = spec if spec is not None else StarPlacementSpec()
    theta = float(rng.uniform(*spec.theta_range))
    alpha = float(rng.uniform(*spec.alpha_range))
    if center is not None:
        star = generate_star(
            gauge, theta, alpha, min_radius=spec.min_radius,
            center=np.asarray(center, dtype=np.float64).reshape(2),
        )
        star.meta["placement"] = {"center_mode": "fixed", "attempt": 0, "clearance_px": None}
        return star

    last_reason = "no_interior_point"
    for attempt in range(1, int(spec.max_attempts) + 1):
        c = sample_interior_point(
            rng,
            gauge.hs,
            min_clearance=spec.min_radius,
            bbox=bbox,
            canvas_size=spec.canvas_size,
            max_tries=spec.max_center_tries,
        )
        if c is None:
            raise StarGenerationError(
                "no_interior_point",
                f"no point with clearance >= {spec.min_radius:.2f} px after "
                f"{spec.max_center_tries} draws",
                {"min_radius": float(spec.min_radius)},
            )
        theta = float(rng.uniform(*spec.theta_range))
        alpha = float(rng.uniform(*spec.alpha_range))
        try:
            star = generate_star(
                gauge, theta, alpha, min_radius=spec.min_radius, center=c
            )
        except StarGenerationError as exc:
            last_reason = exc.reason
            continue
        star.meta["placement"] = {
            "center_mode": "uniform",
            "attempt": attempt,
            "clearance_px": float(np.min(gauge.hs.signed_margins(c))),
        }
        return star
    raise StarGenerationError(
        "placement_failed",
        f"could not place a star in P after {spec.max_attempts} attempts",
        {"last_reason": last_reason},
    )
