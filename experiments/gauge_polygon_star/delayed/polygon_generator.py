"""Deterministic convex polygon built from the *predicted* clean star (plan §5.2).

Nothing here reads a map, an obstacle cloud, a safe corridor or a search result: the
only input is the predicted pentagram (its ten contour vertices plus the fitted
features).  The polygon is a synthetic geometric condition.

Construction (plan §5.2.2 - §5.2.8), batched over samples and *without* random
rejection sampling:

1. layered normals: ``m ~ U{5..10}`` and
   ``phi_j = phi_0 + 2 pi j / m + xi_j``, ``|xi_j| <= 0.2 pi / m``, sorted, with the
   cyclic maximum gap asserted ``< pi`` -- so the half-space intersection is bounded
   by construction (never by retrying);
2. reference point ``c = c0 + rho r (cos psi, sin psi)``, ``rho ~ U(0, 0.08)``,
   ``c0`` the mean of the ten vertices; an offset that leaves the convex hull of the
   predicted vertices is halved (and finally dropped back to ``c0``), never rejected;
3. support distances ``h_j = max_i a_j^T (p_i - c) > 0``;
4. a *containing* polygon first: ``d_j^(0) = h_j + mu_j``, ``mu_j ~ U(0.05r, 0.20r)``;
5. cut faces ``j in K`` share one scalar: ``d_j(tau) = (1 - tau) h_j``, the others
   keep ``h_j + mu_j``; every ``d_j > 0`` for ``tau < 1``;
6. the collision ratio ``C(tau) = Length(Gamma \\ P(tau)) / Length(Gamma)`` is
   evaluated by exact segment / half-space interval clipping (no vertex counting);
7. ``C`` is monotone non-decreasing in ``tau``, so ``C = 0.22`` is found by bisection
   on ``[0, tau_max]`` with ``tau_max = 1 - d_min / min_{j in K} h_j`` (keeps
   ``d_j >= d_min > 0``); if 1-3 cut faces cannot reach the target, one more face is
   cut into -- the same polygon, never a fresh random one;
8. the polygon vertices are recovered in float64 from the half-spaces and every
   validity condition of plan §2.5 is verified: finite, ``d_j > 0``, cyclic normal gap
   ``< pi``, ``>= 3`` distinct vertices, area above a *scale-normalised* floor,
   vertices inside every half-space, ``c`` strictly inside, ``C in [0.15, 0.30]``.

A failure is always a specific, reportable numerical condition -- there is no
"random generator gave up" label and no Ground-Truth fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import GaugeScheduleConfig, PolygonGeneratorConfig
from .gauge_schedule import lambda_initial
from .halfspace_ops import HalfspaceSet, halfspace_gauge, segment_inside_length
from .star_features import StarFeatures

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
    "collision_unreachable",
    "collision_out_of_window",
)
(
    FAIL_OK,
    F_STAR,
    F_STAR_GEOM,
    F_GAP,
    F_CENTRE,
    F_OFFSET,
    F_NAN,
    F_EMPTY,
    F_DEGEN,
    F_UNREACH,
    F_WINDOW,
) = range(len(FAIL_LABELS))

#: labels that mean "the numerical construction itself failed" (plan §5.2.9)
NUMERIC_FAILURE_LABELS = (
    "degenerate_star_geometry",
    "normal_gap",
    "center_outside_hull",
    "nonpositive_offset",
    "non_finite",
    "empty_intersection",
    "degenerate_polygon",
    "collision_unreachable",
    "collision_out_of_window",
)


@dataclass
class PolygonBatch:
    """Generated polygons plus every quantity the reports need."""

    hs: HalfspaceSet  # active faces only, padded to max_edges
    collision_ratio: np.ndarray  # (B,)
    max_gauge: np.ndarray  # (B,)  G_m = max_i g_P(p_i - c)
    lambda_initial: np.ndarray  # (B,)  19 G_m -- reported diagnostic only
    area: np.ndarray  # (B,)
    inradius: np.ndarray  # (B,)  min_j d_j (inscribed radius around c)
    n_vertices: np.ndarray  # (B,)
    edge_count: np.ndarray  # (B,)  non-redundant faces of the intersection
    cut_mask: np.ndarray  # (B, M) faces that cut into the star
    attempts: np.ndarray  # (B,)  cut-face blocks tried (1 = the initial 1-3 faces)
    valid: np.ndarray  # (B,)
    failure: np.ndarray  # (B,) int label, see FAIL_LABELS
    vertices: list[np.ndarray] = field(default_factory=list)
    n_faces: np.ndarray | None = None  # (B,) drawn face count m
    trigger_valid: np.ndarray | None = None  # (B,) trigger star passed the geometry check
    cut_depth_tau: np.ndarray | None = None  # (B,) solved cut depth in (0, 1)
    center_offset_ratio: np.ndarray | None = None  # (B,) |c - c0| / r
    area_ratio: np.ndarray | None = None  # (B,) area / r^2
    scale: np.ndarray | None = None  # (B,) outer radius r of the predicted star
    collision_target: float = 0.22  # C* the solver aims for

    def __len__(self) -> int:
        return int(self.valid.shape[0])

    @property
    def failure_rate(self) -> float:
        return float(np.mean(~self.valid)) if len(self) else 0.0

    def failure_histogram(self) -> dict[str, int]:
        labels, counts = np.unique(self.failure, return_counts=True)
        return {FAIL_LABELS[int(lab)]: int(cnt) for lab, cnt in zip(labels, counts)}

    def subset(self, idx: np.ndarray) -> "PolygonBatch":
        idx = np.asarray(idx)

        def _take(x):
            return None if x is None else x[idx]

        return PolygonBatch(
            hs=self.hs.subset(idx),
            collision_ratio=self.collision_ratio[idx],
            max_gauge=self.max_gauge[idx],
            lambda_initial=self.lambda_initial[idx],
            area=self.area[idx],
            inradius=self.inradius[idx],
            n_vertices=self.n_vertices[idx],
            edge_count=self.edge_count[idx],
            cut_mask=self.cut_mask[idx],
            attempts=self.attempts[idx],
            valid=self.valid[idx],
            failure=self.failure[idx],
            vertices=[self.vertices[i] for i in idx.tolist()],
            n_faces=_take(self.n_faces),
            trigger_valid=_take(self.trigger_valid),
            cut_depth_tau=_take(self.cut_depth_tau),
            center_offset_ratio=_take(self.center_offset_ratio),
            area_ratio=_take(self.area_ratio),
            scale=_take(self.scale),
            collision_target=self.collision_target,
        )

    def summary(self) -> dict:
        ok = self.valid
        trig = self.trigger_valid if self.trigger_valid is not None else np.ones_like(ok)
        hist = self.failure_histogram()
        n_numeric = int(sum(hist.get(k, 0) for k in NUMERIC_FAILURE_LABELS))
        n_trig = int(trig.sum())
        c = self.collision_ratio[ok]
        target = float(self.collision_target)
        return {
            "n_samples": int(len(self)),
            "n_trigger_valid": n_trig,
            "trigger_star_valid_rate": float(n_trig / len(self)) if len(self) else 0.0,
            "n_valid": int(ok.sum()),
            "polygon_valid_rate": float(ok.sum() / n_trig) if n_trig else 0.0,
            "failure_rate": self.failure_rate,
            "failure_histogram": hist,
            "construction_numeric_failure": n_numeric,
            "collision_target": target,
            "collision_target_rate": float(np.mean((c >= 0.15) & (c <= 0.30))) if c.size else 0.0,
            "attempts_mean": float(self.attempts.mean()) if len(self) else 0.0,
            "attempts_max": int(self.attempts.max()) if len(self) else 0,
            "collision_ratio": _stats(self.collision_ratio[ok]),
            "max_gauge": _stats(self.max_gauge[ok]),
            "lambda_initial": _stats(self.lambda_initial[ok]),
            "area_px2": _stats(self.area[ok]),
            "inradius_px": _stats(self.inradius[ok]),
            "n_faces_histogram": _hist(self.n_faces[ok]) if self.n_faces is not None else {},
            "edge_count_histogram": _hist(self.edge_count[ok]),
            "num_cut_edges_histogram": _hist(self.cut_mask[ok].sum(axis=1)),
            "cut_depth_tau": _stats(self.cut_depth_tau[ok]) if self.cut_depth_tau is not None else {},
            "center_offset_ratio": _stats(self.center_offset_ratio[ok]) if self.center_offset_ratio is not None else {},
            "polygon_area_ratio": _stats(self.area_ratio[ok]) if self.area_ratio is not None else {},
            "excluded_from_polygon_denominator": int(len(self) - n_trig),
        }


def _stats(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64)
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
    """Signed distance of ``probe`` inside the pentagon of the outer tips, (B,).

    ``points`` is ``(B, 10, 2)`` in contour order and the even indices are the outer
    tips, so ``points[:, ::2]`` is a convex pentagon *contained in* the convex hull of
    all ten vertices: a positive slack there proves ``probe`` is strictly inside the
    full hull (plan §5.2.3).  Cheaper than a per-row ``ConvexHull`` and conservative.
    """
    pent = np.asarray(points)[:, ::2]
    edge = np.roll(pent, -1, axis=1) - pent
    rel = np.asarray(probe)[:, None, :] - pent
    cross = edge[..., 0] * rel[..., 1] - edge[..., 1] * rel[..., 0]
    orient = np.sign(cross.sum(axis=1, keepdims=True))
    orient = np.where(orient == 0.0, 1.0, orient)
    return (orient * cross).min(axis=1)


def _spread_ratio(points: np.ndarray) -> np.ndarray:
    """``sqrt(lambda_min / lambda_max)`` of the vertex covariance, (B,).

    Zero for collinear / collapsed vertex sets (plan §5.2.1 "顶点不全部共线").
    """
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


def _reconstruct(normals: np.ndarray, d: np.ndarray, mask: np.ndarray, center: np.ndarray,
                 tol: np.ndarray):
    """Recover the half-space intersection in float64 (plan §5.2.8).

    Returns ``(area, n_vertices, vertices, feasible, active_faces, max_radius)`` where
    ``vertices`` holds all candidate intersections ordered by polar angle around
    ``center`` and ``feasible`` flags the prefix that is actually on the boundary.
    """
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
    features: StarFeatures,
    rng: np.random.Generator,
    cfg: PolygonGeneratorConfig | None = None,
    schedule_cfg: GaugeScheduleConfig | None = None,
) -> PolygonBatch:
    """Construct one convex polygon per predicted star (batched, deterministic)."""
    cfg = cfg or PolygonGeneratorConfig()
    schedule_cfg = schedule_cfg or GaugeScheduleConfig()
    if not cfg.deterministic_seed:  # pragma: no cover - reproducibility escape hatch
        rng = np.random.default_rng()
    v_all = np.asarray(star_vertices, dtype=np.float64)
    if v_all.ndim != 3 or v_all.shape[1:] != (10, 2):
        raise ValueError(f"expected (B,10,2) star vertices, got {v_all.shape}")
    if len(features) != v_all.shape[0]:
        raise ValueError("star_vertices and features disagree on batch size")

    n_total = v_all.shape[0]
    m_max = int(cfg.max_edges)
    target = float(cfg.collision_target)
    lo_c, hi_c = float(cfg.collision_ratio_min), float(cfg.collision_ratio_max)

    normals_out = np.zeros((n_total, m_max, 2))
    d_out = np.zeros((n_total, m_max))
    center_out = np.zeros((n_total, 2))
    mask_out = np.zeros((n_total, m_max), dtype=bool)
    cut_out = np.zeros((n_total, m_max), dtype=bool)
    C_out = np.full(n_total, np.nan)
    G_out = np.full(n_total, np.nan)
    lam_out = np.full(n_total, np.nan)
    area_out = np.full(n_total, np.nan)
    inrad_out = np.full(n_total, np.nan)
    tau_out = np.full(n_total, np.nan)
    offset_ratio = np.full(n_total, np.nan)
    area_ratio = np.full(n_total, np.nan)
    nvert_out = np.zeros(n_total, dtype=np.int64)
    ec_out = np.zeros(n_total, dtype=np.int64)
    attempts = np.zeros(n_total, dtype=np.int64)
    n_faces_out = np.zeros(n_total, dtype=np.int64)
    failure = np.full(n_total, F_STAR, dtype=np.int64)
    valid = np.zeros(n_total, dtype=bool)
    vertices_out: list[np.ndarray] = [np.zeros((0, 2)) for _ in range(n_total)]

    # ---- trigger-geometry checks (plan §5.2.1): never a polygon failure
    finite = np.all(np.isfinite(v_all), axis=(1, 2))
    center0_all = v_all.mean(axis=1)
    radius_all = np.linalg.norm(v_all - center0_all[:, None, :], axis=2).max(axis=1)
    spread_all = _spread_ratio(v_all)
    trigger_valid = np.asarray(features.valid, dtype=bool) & finite
    star_geom_ok = (
        finite
        & (radius_all > cfg.min_radius_px)
        & (spread_all > cfg.spread_ratio_floor)
    )
    failure[~trigger_valid] = F_STAR
    failure[trigger_valid & ~star_geom_ok] = F_STAR_GEOM
    pending = np.nonzero(trigger_valid & star_geom_ok)[0]

    if pending.size:
        n_row = pending.size
        v = v_all[pending]
        center0 = center0_all[pending]
        radius = radius_all[pending]

        # ---- §5.2.2 layered normals, bounded by construction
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
        # padded columns are pushed to the end by a large *finite* sentinel so the
        # sorting never produces inf - inf in the gap statistics
        phi = np.sort(np.where(edge_mask, phi, 1e6), axis=1)
        gaps = np.diff(phi[:, :m_max], axis=1)
        last_phi = np.take_along_axis(phi, (m - 1)[:, None], axis=1)[:, 0]
        wrap_gap = phi[:, 0] + 2.0 * np.pi - last_phi
        real_gaps = np.where(col[:, : m_max - 1] < (m - 1)[:, None], gaps, -np.inf)
        gap_max = np.maximum(real_gaps.max(axis=1), wrap_gap)
        gap_ok = gap_max < np.pi - cfg.normal_gap_tol
        cos_sin = np.stack([np.cos(np.where(edge_mask, phi, 0.0)),
                            np.sin(np.where(edge_mask, phi, 0.0))], axis=-1)
        normals = np.where(edge_mask[..., None], cos_sin, 0.0)

        # ---- §5.2.3 reference point: mean, plus a checked small offset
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
        center_bad &= center_slack0 < 0.0  # c0 itself unusable -> real failure

        # ---- §5.2.4 support distances and the containing polygon
        rel = v - center[:, None, :]
        h = np.einsum("bkj,bmj->bkm", rel, normals).max(axis=1)  # (n_row, m_max)
        mu = rng.uniform(cfg.clearance_fraction[0], cfg.clearance_fraction[1],
                         size=(n_row, m_max)) * radius[:, None]
        base_d = h + mu
        d_min = np.maximum(cfg.min_offset_rel * radius, 1e-12)

        support_bad = np.where(edge_mask, h <= 0.0, False).any(axis=1)
        base_bad = (~gap_ok) | (~np.isfinite(h).all(axis=1)) | support_bad | center_bad

        # priority order of the *real* cut faces (padded columns rank last)
        prio = np.where(edge_mask, rng.random((n_row, m_max)), np.inf)
        cut_rank = np.argsort(np.argsort(prio, axis=1), axis=1)
        # §5.2.5: the initial cut set holds 1-3 faces; extra faces are only added
        # when those cannot reach the target collision ratio
        n_cut_init = rng.integers(int(cfg.min_cut_edges), int(cfg.max_cut_edges) + 1,
                                  size=n_row)

        resolved = np.zeros(n_row, dtype=bool)
        failed = base_bad.copy()
        not_finite = ~np.isfinite(h).all(axis=1)
        failure[pending[not_finite]] = F_NAN
        failure[pending[~not_finite & ~gap_ok]] = F_GAP
        failure[pending[~not_finite & gap_ok & center_bad]] = F_CENTRE
        failure[pending[~not_finite & gap_ok & ~center_bad & support_bad]] = F_OFFSET

        def _collision(tau: np.ndarray, rows: np.ndarray, cut: np.ndarray):
            """Exact ``C(tau)`` for ``rows`` (plan §5.2.6) plus the offsets used."""
            d = np.where(cut[rows], (1.0 - tau[:, None]) * h[rows], base_d[rows])
            hs = HalfspaceSet(normals=normals[rows], d=d, center=center[rows],
                              mask=edge_mask[rows])
            inside, total = segment_inside_length(
                v[rows], np.roll(v[rows], -1, axis=1), hs
            )
            return 1.0 - inside.sum(axis=1) / np.maximum(total.sum(axis=1), 1e-12), d

        # ---- §5.2.5 - §5.2.7 monotone cut depth, one extra face at a time
        for extra in range(0, m_max):
            todo = np.nonzero(~resolved & ~failed)[0]
            if todo.size == 0:
                break
            attempts[pending[todo]] += 1
            n_cut = np.minimum(n_cut_init[todo] + extra, m[todo])
            cut = np.zeros((n_row, m_max), dtype=bool)
            cut[todo] = (cut_rank[todo] < n_cut[:, None]) & edge_mask[todo]

            h_min_cut = np.where(cut[todo], h[todo], np.inf).min(axis=1)
            tau_max = 1.0 - d_min[todo] / np.maximum(h_min_cut, 1e-300)
            reachable = np.isfinite(tau_max) & (tau_max > 0.0)
            c_hi = np.full(todo.size, -np.inf)
            if np.any(reachable):
                idx_r = np.nonzero(reachable)[0]
                c_hi[idx_r] = _collision(np.clip(tau_max[idx_r], 0.0, 1.0), todo[idx_r],
                                         cut)[0]
            feasible = reachable & (c_hi >= target)

            if np.any(feasible):
                idx_f = np.nonzero(feasible)[0]
                src_all = todo[idx_f]
                lo = np.zeros(idx_f.size)
                hi = tau_max[idx_f]
                for _ in range(int(cfg.bisection_iters)):
                    mid = 0.5 * (lo + hi)
                    c_mid, _ = _collision(mid, src_all, cut)
                    below = np.nan_to_num(c_mid, nan=-np.inf) < target
                    lo = np.where(below, mid, lo)
                    hi = np.where(below, hi, mid)
                tau = 0.5 * (lo + hi)
                c_star, d_star = _collision(tau, src_all, cut)

                rows = pending[src_all]
                ok_len = np.isfinite(c_star) & (c_star >= lo_c) & (c_star <= hi_c)
                bad_len = ~np.isfinite(c_star)
                failure[rows[bad_len]] = F_NAN
                failure[rows[~bad_len & ~ok_len]] = F_WINDOW
                failed[src_all[~bad_len & ~ok_len]] = True
                resolved[src_all] = True

                keep = np.nonzero(ok_len)[0]
                if keep.size:
                    src_k = src_all[keep]
                    tol = np.maximum(1e-9, 1e-7 * radius[src_k])
                    area, n_vert, verts_abs, feas, active, max_radius = _reconstruct(
                        normals[src_k], d_star[keep], edge_mask[src_k], center[src_k], tol,
                    )
                    scene_r = radius[src_k]
                    geom_ok = (
                        (n_vert >= 3)
                        & np.isfinite(area)
                        & (area > cfg.area_rel_floor * scene_r**2)
                        & (active.sum(axis=1) >= 3)
                        & (max_radius <= cfg.max_vertex_radius_fraction * scene_r)
                    )
                    for jj in range(keep.size):
                        g_row = rows[keep[jj]]
                        src = src_k[jj]
                        if not geom_ok[jj]:
                            failure[g_row] = F_EMPTY if n_vert[jj] < 3 else F_DEGEN
                            failed[src] = True
                            continue
                        normals_out[g_row] = normals[src]
                        d_out[g_row] = d_star[keep[jj]]
                        center_out[g_row] = center[src]
                        mask_out[g_row] = edge_mask[src]
                        cut_out[g_row] = cut[src] & edge_mask[src]
                        C_out[g_row] = c_star[keep[jj]]
                        area_out[g_row] = area[jj]
                        inrad_out[g_row] = float(d_star[keep[jj]][edge_mask[src]].min())
                        nvert_out[g_row] = int(n_vert[jj])
                        ec_out[g_row] = int(active[jj].sum())
                        tau_out[g_row] = tau[keep[jj]]
                        offset_ratio[g_row] = float(
                            np.linalg.norm(center[src] - center0[src]) / radius[src]
                        )
                        area_ratio[g_row] = float(area[jj] / radius[src] ** 2)
                        n_faces_out[g_row] = int(m[src])
                        vertices_out[g_row] = verts_abs[jj][feas[jj]]
                        failure[g_row] = FAIL_OK
                        valid[g_row] = True

        # ---- faces never reached the target even with every edge cut
        stuck = ~resolved & ~failed
        failure[pending[stuck]] = F_UNREACH
        for src in np.nonzero(stuck)[0]:
            row = pending[src]
            # the containing polygon (tau = 0) is still a valid, bounded polygon:
            # record its diagnostics so the failure is fully reported.
            center_out[row] = center[src]
            n_faces_out[row] = int(m[src])
            offset_ratio[row] = float(
                np.linalg.norm(center[src] - center0[src]) / radius[src]
            )

    hs = HalfspaceSet(normals=normals_out, d=d_out, center=center_out, mask=mask_out)
    if np.any(valid):
        idx = np.nonzero(valid)[0]
        g = halfspace_gauge(v_all[idx], hs.subset(idx)).max(axis=1)
        G_out[idx] = g
        lam_out[idx] = lambda_initial(g, schedule_cfg)

    return PolygonBatch(
        hs=hs,
        collision_ratio=C_out,
        max_gauge=G_out,
        lambda_initial=lam_out,
        area=area_out,
        inradius=inrad_out,
        n_vertices=nvert_out,
        edge_count=ec_out,
        cut_mask=cut_out,
        attempts=attempts,
        valid=valid,
        failure=failure,
        vertices=vertices_out,
        n_faces=n_faces_out,
        trigger_valid=trigger_valid,
        cut_depth_tau=tau_out,
        center_offset_ratio=offset_ratio,
        area_ratio=area_ratio,
        scale=radius_all,
        collision_target=target,
    )


def generate_polygon(
    star_vertices: np.ndarray,
    features: StarFeatures,
    rng: np.random.Generator,
    cfg: PolygonGeneratorConfig | None = None,
    schedule_cfg: GaugeScheduleConfig | None = None,
) -> PolygonBatch:
    """Single-sample wrapper (B = 1) for the sampler, the CLI and the tests."""
    v = np.asarray(star_vertices, dtype=np.float64)
    if v.ndim == 2:
        v = v[None]
    return generate_polygons(v, features, rng, cfg, schedule_cfg)
