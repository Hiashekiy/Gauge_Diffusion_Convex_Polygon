"""Deterministic polygon construction from the predicted clean star (plan v3 §4).

One generator for training and inference (the only allowed difference is that the
offline calibration may look at labels).  For every predicted star the polygon is

    P_m = { x : a_j^T (x - c) <= d_j },     d_j = h_j^pred + rho_cal * r_m + mu_j,

with

* ``a_j``    stratified-angular unit normals, ``m in [min_edges, max_edges]``, with a
             bounded phase jitter and the hard requirement ``max gap < pi`` (§4.2),
* ``c``      the predicted centre plus a *verified* offset inside the star hull (§4.3),
* ``h_j``    ``max_i a_j^T (X0_hat_m,i - c)``, the support of the prediction (§4.4),
* ``r_m``    ``max_i ||X0_hat_m,i - c||``,
* ``rho_cal``the calibrated inverse-map margin from :mod:`calibration` (§4.5),
* ``mu_j``   a non-negative random slack ``~ U(slack_fraction) * r_m`` (§4.6).

``d_j >= h_j`` holds by construction, so ``P_m`` always contains the whole
predicted star, and ``rho_cal`` is what makes it contain the *Ground-Truth* star
with a Gauge margin.  There is no rejection sampling, no cut-and-bisect stage and
no collision target: the plan explicitly retires the "polygon must cut 15-30% of
the star" requirement, because a polygon that clips the star cannot encode the
label invertibly (§0.2, §4.6).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .halfspace_ops import HalfspaceSet, halfspace_gauge, halfspace_margin

FAIL_OK = 0
F_STAR = 1  # invalid_trigger_star      -- the prediction itself is unusable
F_STAR_GEOM = 2  # degenerate_star_geometry
F_GAP = 3  # normal_gap
F_CENTRE = 4  # center_outside_hull
F_OFFSET = 5  # nonpositive_offset
F_NAN = 6  # non_finite
F_EMPTY = 7  # empty_intersection
F_DEGEN = 8  # degenerate_polygon

FAIL_LABELS = (
    "ok",
    "invalid_trigger_star",
    "degenerate_star_geometry",
    "normal_gap",
    "center_outside_hull",
    "nonpositive_offset",
    "non_finite",
    "empty_intersection",
    "degenerate_polygon",
)
#: Problems of the trigger star itself are not construction failures (§5.3).
NUMERIC_FAILURE_LABELS = frozenset(FAIL_LABELS[2:])


@dataclass
class PolygonBatch:
    """A batch of polygons plus the construction diagnostics of §4.6."""

    hs: HalfspaceSet
    valid: np.ndarray
    failure: np.ndarray
    trigger_valid: np.ndarray
    rho_cal: float  # (,)     calibrated margin used for every row
    mu: np.ndarray  # (B, M)  random slack
    h_pred: np.ndarray  # (B, M)  predicted support h_j^pred
    radius: np.ndarray  # (B,)   r_m
    area: np.ndarray  # (B,)
    inradius: np.ndarray  # (B,)
    n_vertices: np.ndarray  # (B,)   vertices of the reconstructed intersection
    edge_count: np.ndarray  # (B,)   active faces
    n_faces: np.ndarray  # (B,)      sampled normals
    center_offset_ratio: np.ndarray  # (B,)  ||c - centre_of_star|| / r_m
    area_ratio: np.ndarray  # (B,)   area / r_m^2
    pred_gauge_max: np.ndarray  # (B,)  max_i g_{P_m}(X0_hat_i - c), must be <= 1
    vertices: list[np.ndarray] = field(default_factory=list)

    def __len__(self) -> int:
        return int(self.hs.batch)

    @property
    def failure_rate(self) -> float:
        return float(np.mean(self.failure != FAIL_OK)) if len(self) else 0.0

    def failure_histogram(self) -> dict[str, int]:
        k, c = np.unique(self.failure, return_counts=True)
        return {FAIL_LABELS[int(a)]: int(b) for a, b in zip(k, c)}

    def subset(self, idx: np.ndarray) -> "PolygonBatch":
        idx = np.asarray(idx)
        return PolygonBatch(
            hs=self.hs.subset(idx),
            valid=self.valid[idx],
            failure=self.failure[idx],
            trigger_valid=self.trigger_valid[idx],
            rho_cal=self.rho_cal,
            mu=self.mu[idx],
            h_pred=self.h_pred[idx],
            radius=self.radius[idx],
            area=self.area[idx],
            inradius=self.inradius[idx],
            n_vertices=self.n_vertices[idx],
            edge_count=self.edge_count[idx],
            n_faces=self.n_faces[idx],
            center_offset_ratio=self.center_offset_ratio[idx],
            area_ratio=self.area_ratio[idx],
            pred_gauge_max=self.pred_gauge_max[idx],
            vertices=[self.vertices[i] for i in idx],
        )

    def summary(self) -> dict:
        n = len(self)
        trig = int(self.trigger_valid.sum())
        ok = self.valid
        numeric_fail = np.isin(self.failure[~self.trigger_valid], list(NUMERIC_FAILURE_LABELS))
        r = np.maximum(self.radius[ok], 1e-12)
        return {
            "n": n,
            "trigger_star_valid": trig,
            "trigger_star_valid_rate": float(trig / n) if n else 0.0,
            "polygon_valid": int(ok.sum()),
            "polygon_valid_rate": float(ok.sum() / trig) if trig else 0.0,
            "construction_numeric_failure": int(numeric_fail.sum()),
            "failure_histogram": self.failure_histogram(),
            "excluded_from_polygon_denominator": int(n - trig),
            "rho_cal": float(self.rho_cal),
            "slack_ratio": _stats(self.mu[ok] / r[:, None]),
            "support_ratio": _stats(self.h_pred[ok] / r[:, None]),
            "offset_ratio": _stats(
                np.where(self.hs.mask[ok], self.hs.d[ok] / r[:, None], np.nan)
            ),
            "n_faces_histogram": _hist(self.n_faces[ok]),
            "edge_count_histogram": _hist(self.edge_count[ok]),
            "center_offset_ratio": _stats(self.center_offset_ratio[ok]),
            "polygon_area_ratio": _stats(self.area_ratio[ok]),
            "pred_gauge_max": _stats(self.pred_gauge_max[ok]),
            "pred_containment_rate": (
                float(np.mean(self.pred_gauge_max[ok] <= 1.0 + 1e-9)) if ok.any() else 0.0
            ),
        }


def _stats(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {}
    return {
        "count": int(x.size),
        "min": float(np.min(x)),
        "mean": float(np.mean(x)),
        "p50": float(np.percentile(x, 50)),
        "max": float(np.max(x)),
    }


def _hist(x: np.ndarray) -> dict[str, int]:
    if np.asarray(x).size == 0:
        return {}
    k, c = np.unique(np.asarray(x), return_counts=True)
    return {str(int(a)): int(b) for a, b in zip(k, c)}


# --------------------------------------------------------------------------
def _star_hull_slack(points: np.ndarray, probe: np.ndarray) -> np.ndarray:
    """Signed distance of ``probe`` inside the outer pentagon of a star (B,).

    The even vertices are the outer spikes, whose convex hull is contained in the
    hull of all ten vertices, so a positive value here proves ``probe`` lies
    strictly inside the full hull (conservative and vectorised).
    """
    pent = np.asarray(points)[:, ::2]
    edge = np.roll(pent, -1, axis=1) - pent
    rel = np.asarray(probe)[:, None, :] - pent
    cross = edge[..., 0] * rel[..., 1] - edge[..., 1] * rel[..., 0]
    orient = np.sign(cross.sum(axis=1, keepdims=True))
    orient = np.where(orient == 0.0, 1.0, orient)
    return (orient * cross).min(axis=1)


def _spread_ratio(points: np.ndarray) -> np.ndarray:
    """``sqrt(lambda_min / lambda_max)`` of the vertex covariance (0 if collapsed)."""
    rel = np.asarray(points) - np.asarray(points).mean(axis=1, keepdims=True)
    n = rel.shape[1]
    cxx = np.einsum("bi,bi->b", rel[..., 0], rel[..., 0]) / n
    cyy = np.einsum("bi,bi->b", rel[..., 1], rel[..., 1]) / n
    cxy = np.einsum("bi,bi->b", rel[..., 0], rel[..., 1]) / n
    tr = cxx + cyy
    det = cxx * cyy - cxy * cxy
    disc = np.sqrt(np.maximum(0.25 * tr * tr - det, 0.0))
    lmax = 0.5 * tr + disc
    lmin = 0.5 * tr - disc
    return np.sqrt(np.maximum(lmin, 0.0) / np.maximum(lmax, 1e-300))


def _offsets(h: np.ndarray, mu: np.ndarray, rho_cal: float, radius: np.ndarray) -> np.ndarray:
    """``d_j = h_j + rho_cal * r_m + mu_j`` (§4.6) -- never below ``h_j``."""
    return h + float(rho_cal) * radius[:, None] + mu


def _reconstruct(
    normals: np.ndarray,
    d: np.ndarray,
    mask: np.ndarray,
    center: np.ndarray,
    tol: np.ndarray,
):
    """Vertices of the half-space intersection in float64 (pairwise + feasibility)."""
    _b, m, _ = normals.shape
    i, j = np.triu_indices(m, 1)
    aj, ak = normals[:, i, :], normals[:, j, :]
    dj, dk = d[:, i], d[:, j]
    det = aj[:, :, 0] * ak[:, :, 1] - aj[:, :, 1] * ak[:, :, 0]
    ok = mask[:, i] & mask[:, j] & (np.abs(det) > 1e-12)
    safe = np.where(ok, det, 1.0)
    vx = (ak[:, :, 1] * dj - aj[:, :, 1] * dk) / safe
    vy = (-ak[:, :, 0] * dj + aj[:, :, 0] * dk) / safe
    pts = np.stack([vx, vy], axis=-1)  # relative to the reference point

    slack = d[:, None, :] - np.einsum("bpj,bmj->bpm", pts, normals)
    feasible = ok & np.all(np.isfinite(pts), axis=2)
    feasible &= np.where(mask[:, None, :], slack >= -tol[:, None, None], True).all(axis=2)

    ang = np.arctan2(pts[..., 1], pts[..., 0])
    order = np.argsort(np.where(feasible, ang, np.inf), axis=1)
    pts_sorted = np.take_along_axis(pts, order[..., None], axis=1)
    feas_sorted = np.take_along_axis(feasible, order, axis=1)
    n_vert = feas_sorted.sum(axis=1)

    k = pts.shape[1]
    ar = np.arange(k)[None, :]
    nxt = np.where(ar + 1 < n_vert[:, None], ar + 1, 0)
    nxt = np.clip(nxt, 0, k - 1)
    p2 = np.take_along_axis(pts_sorted, nxt[..., None], axis=1)
    cross = pts_sorted[..., 0] * p2[..., 1] - pts_sorted[..., 1] * p2[..., 0]
    keep = feas_sorted & (ar < n_vert[:, None])
    area = 0.5 * np.abs(np.where(keep, cross, 0.0).sum(axis=1))

    slack_sorted = d[:, None, :] - np.einsum(
        "bpj,bmj->bpm", np.where(feas_sorted[..., None], pts_sorted, 0.0), normals
    )
    min_slack = np.where(feas_sorted[:, :, None], slack_sorted, np.inf).min(axis=1)
    active = mask & (min_slack <= tol[:, None])
    radius = np.linalg.norm(pts_sorted, axis=2)
    max_radius = np.where(feas_sorted, radius, 0.0).max(axis=1)
    return area, n_vert, pts_sorted + center[:, None, :], feas_sorted, active, max_radius


# --------------------------------------------------------------------------
def generate_polygons(
    star_vertices: np.ndarray,
    features,
    rng: np.random.Generator,
    cfg=None,
    rho_cal: float | None = None,
) -> PolygonBatch:
    """Build one convex polygon per predicted star (§4.2-§4.6), vectorised."""
    from .config import PolygonGeneratorConfig

    cfg = cfg or PolygonGeneratorConfig()
    rho = float(cfg.rho_cal_default if rho_cal is None else rho_cal)
    if not np.isfinite(rho) or rho < 0.0:
        raise ValueError(f"rho_cal must be finite and >= 0, got {rho}")
    if not cfg.deterministic_seed:  # pragma: no cover - reproducibility escape hatch
        rng = np.random.default_rng()

    v_all = np.asarray(star_vertices, dtype=np.float64)
    if v_all.ndim != 3 or v_all.shape[1:] != (10, 2):
        raise ValueError(f"expected (B,10,2) star vertices, got {v_all.shape}")
    if len(features) != v_all.shape[0]:
        raise ValueError("star_vertices and features disagree on batch size")

    n_total = v_all.shape[0]
    m_max = int(cfg.max_edges)

    normals_out = np.zeros((n_total, m_max, 2))
    d_out = np.zeros((n_total, m_max))
    center_out = np.zeros((n_total, 2))
    mask_out = np.zeros((n_total, m_max), dtype=bool)
    mu_out = np.zeros((n_total, m_max))
    h_out = np.zeros((n_total, m_max))
    area_out = np.full(n_total, np.nan)
    inrad_out = np.full(n_total, np.nan)
    offset_ratio = np.full(n_total, np.nan)
    area_ratio = np.full(n_total, np.nan)
    pred_gauge = np.full(n_total, np.nan)
    nvert_out = np.zeros(n_total, dtype=np.int64)
    ec_out = np.zeros(n_total, dtype=np.int64)
    n_faces_out = np.zeros(n_total, dtype=np.int64)
    failure = np.full(n_total, F_STAR, dtype=np.int64)
    valid = np.zeros(n_total, dtype=bool)
    vertices_out: list[np.ndarray] = [np.zeros((0, 2)) for _ in range(n_total)]

    # ---- sanity of the trigger star itself (not a construction failure, §5.3)
    finite = np.all(np.isfinite(v_all), axis=(1, 2))
    center0_all = v_all.mean(axis=1)
    radius_all = np.linalg.norm(v_all - center0_all[:, None, :], axis=2).max(axis=1)
    spread_all = _spread_ratio(v_all)
    trigger_valid = np.asarray(features.valid, dtype=bool) & finite
    star_geom_ok = (
        finite & (radius_all > cfg.min_radius_px) & (spread_all > cfg.spread_ratio_floor)
    )
    failure[trigger_valid & ~star_geom_ok] = F_STAR_GEOM
    pending = np.nonzero(trigger_valid & star_geom_ok)[0]

    if pending.size:
        n_row = pending.size
        v = v_all[pending]
        center0 = center0_all[pending]
        radius = radius_all[pending]

        # ---- stratified normals (§4.2)
        m = rng.integers(cfg.min_edges, m_max + 1, size=n_row)
        col = np.arange(m_max)[None, :]
        edge_mask = col < m[:, None]
        jitter = rng.uniform(-1.0, 1.0, size=(n_row, m_max)) * (
            cfg.normal_phase_jitter * np.pi / m[:, None]
        )
        phi = (
            rng.uniform(0.0, 2.0 * np.pi, size=n_row)[:, None]
            + 2.0 * np.pi * col / m[:, None]
            + jitter
        )
        phi = np.sort(np.where(edge_mask, phi, 1e6), axis=1)
        gaps = np.diff(phi[:, :m_max], axis=1)
        last_phi = np.take_along_axis(phi, (m - 1)[:, None], axis=1)[:, 0]
        wrap_gap = phi[:, 0] + 2.0 * np.pi - last_phi
        real_gaps = np.where(col[:, : m_max - 1] < (m - 1)[:, None], gaps, -np.inf)
        gap_max = np.maximum(real_gaps.max(axis=1), wrap_gap)
        gap_ok = gap_max < np.pi - cfg.normal_gap_tol
        cos_sin = np.stack(
            [np.cos(np.where(edge_mask, phi, 0.0)), np.sin(np.where(edge_mask, phi, 0.0))],
            axis=-1,
        )
        normals = np.where(edge_mask[..., None], cos_sin, 0.0)

        # ---- reference point: star centre plus a verified offset (§4.3)
        rad = rng.uniform(0.0, cfg.center_offset_fraction, size=n_row) * radius
        ang = rng.uniform(0.0, 2.0 * np.pi, size=n_row)
        center = center0 + rad[:, None] * np.stack([np.cos(ang), np.sin(ang)], axis=1)
        margin = cfg.center_margin_fraction * radius
        for _ in range(6):
            bad = _star_hull_slack(v, center) < margin
            if not np.any(bad):
                break
            center[bad] = center0[bad] + 0.5 * (center[bad] - center0[bad])
        center_slack0 = _star_hull_slack(v, center0)
        center_bad = _star_hull_slack(v, center) < margin
        center = np.where(center_bad[:, None], center0, center)
        center_bad &= center_slack0 < 0.0

        # ---- support + calibrated margin + non-negative slack (§4.4, §4.6)
        rel = v - center[:, None, :]
        h = np.einsum("bkj,bmj->bkm", rel, normals).max(axis=1)  # (n_row, m_max)
        mu = (
            rng.uniform(cfg.slack_fraction[0], cfg.slack_fraction[1], size=(n_row, m_max))
            * radius[:, None]
        )
        d = np.where(edge_mask, _offsets(h, mu, rho, radius), h)

        support_bad = np.where(edge_mask, h <= 0.0, False).any(axis=1)
        not_finite = ~np.isfinite(h).all(axis=1) | ~np.isfinite(d).all(axis=1)
        base_bad = not_finite | (~gap_ok) | support_bad | center_bad
        failure[pending[not_finite]] = F_NAN
        failure[pending[~not_finite & ~gap_ok]] = F_GAP
        failure[pending[~not_finite & gap_ok & center_bad]] = F_CENTRE
        failure[pending[~not_finite & gap_ok & ~center_bad & support_bad]] = F_OFFSET

        good = ~base_bad
        if np.any(good):
            src = np.nonzero(good)[0]
            rows = pending[src]
            d_good = d[src]
            normals_good = normals[src]
            mask_good = edge_mask[src]
            radius_good = radius[src]

            tol = np.maximum(1e-9, 1e-7 * radius_good)
            area, n_vert, verts_abs, feas, active, max_radius = _reconstruct(
                normals_good, d_good, mask_good, center[src], tol
            )
            geom_ok = (
                (n_vert >= 3)
                & np.isfinite(area)
                & (area > cfg.area_rel_floor * radius_good**2)
                & (active.sum(axis=1) >= 3)
                & (max_radius <= cfg.max_vertex_radius_fraction * radius_good)
            )
            failure[rows[(n_vert >= 3) & ~np.isfinite(area)]] = F_NAN
            failure[rows[(n_vert >= 3) & np.isfinite(area) & ~geom_ok]] = F_DEGEN
            failure[rows[(n_vert < 3)]] = F_EMPTY

            hs_tmp = HalfspaceSet(
                normals=normals_good, d=d_good, center=center[src], mask=mask_good
            )
            gauge = halfspace_gauge(v[src], hs_tmp).max(axis=1)
            contained = gauge <= 1.0 + 1e-9
            failure[rows[geom_ok & ~contained]] = F_OFFSET

            keep = np.nonzero(geom_ok & contained)[0]
            for jj in keep:  # compact index into the ``src`` subset
                g_row = rows[jj]
                s = src[jj]
                normals_out[g_row] = normals_good[jj]
                d_out[g_row] = d_good[jj]
                center_out[g_row] = center[s]
                mask_out[g_row] = mask_good[jj]
                mu_out[g_row] = mu[s]
                h_out[g_row] = h[s]
                area_out[g_row] = area[jj]
                inrad_out[g_row] = float(np.min(d_good[jj][mask_good[jj]]))
                nvert_out[g_row] = int(n_vert[jj])
                ec_out[g_row] = int(active[jj].sum())
                offset_ratio[g_row] = float(
                    np.linalg.norm(center[s] - center0[s]) / radius[s]
                )
                area_ratio[g_row] = float(area[jj] / radius[s] ** 2)
                pred_gauge[g_row] = float(gauge[jj])
                n_faces_out[g_row] = int(m[s])
                vertices_out[g_row] = verts_abs[jj][feas[jj]]
                failure[g_row] = FAIL_OK
                valid[g_row] = True

    hs = HalfspaceSet(normals=normals_out, d=d_out, center=center_out, mask=mask_out)
    return PolygonBatch(
        hs=hs,
        valid=valid,
        failure=failure,
        trigger_valid=trigger_valid,
        rho_cal=rho,
        mu=mu_out,
        h_pred=h_out,
        radius=radius_all,
        area=area_out,
        inradius=inrad_out,
        n_vertices=nvert_out,
        edge_count=ec_out,
        n_faces=n_faces_out,
        center_offset_ratio=offset_ratio,
        area_ratio=area_ratio,
        pred_gauge_max=pred_gauge,
        vertices=vertices_out,
    )


def generate_polygon(
    star_vertices: np.ndarray,
    features,
    rng: np.random.Generator,
    cfg=None,
    rho_cal: float | None = None,
) -> PolygonBatch:
    """Single-sample wrapper (``B = 1``)."""
    v = np.asarray(star_vertices, dtype=np.float64)
    if v.ndim == 2:
        v = v[None]
    if len(features) != 1:
        raise ValueError("features batch size must be 1")
    return generate_polygons(v, features, rng, cfg, rho_cal=rho_cal)


def polygon_margin(star_vertices: np.ndarray, batch: PolygonBatch) -> np.ndarray:
    """Smallest per-face margin of the star vertices inside ``P`` (pixels)."""
    m = halfspace_margin(star_vertices, batch.hs)
    return m.min(axis=1) if m.ndim > 1 else m
