"""Random convex polygon generated from the *predicted* clean star (plan section 3).

Nothing here reads a map, an obstacle point cloud, a safe corridor or any search
result: the only input is the predicted pentagram ``X0_hat^(m)`` (its vertices and
its fitted features).  The polygon is a synthetic geometric condition.

Construction (section 3.2), batched over samples:

1. ``m ~ U{5..10}`` normal directions ``phi_j``, sorted, with
   ``max_j (phi_{j+1} - phi_j) < pi`` (rejection, which also makes the
   half-space intersection bounded);
2. reference point ``c = o_m + dc`` with ``|dc| <= f_c r_m`` and verified to sit
   strictly inside the convex hull of the predicted vertices with a margin;
3. support values ``h_j = max_i a_j^T (p_i - c)`` over the predicted contour
   vertices ``p_i``;
4. 1-3 randomly chosen *cut* faces get ``d_j = h_j - delta_j`` (they cut into the
   star), the others ``d_j = h_j + mu_j``;
5. validity (section 3.3): unit normals, angle gap, ``d_j > margin``, non-empty
   bounded intersection, area/inradius floors, redundant half-spaces removed,
   ``<= 10`` effective edges, convex vertex order;
6. collision ratio ``C = Length(Gamma \\ P) / Length(Gamma)`` (section 3.4) by
   *exact* segment / half-space clipping, required to lie in ``[0.15, 0.30]``;
   otherwise the cut depth of the *same* proposal is adapted and retried
   (section 3.4 allows "adjust the cut depth or resample the normals");
7. ``G_m = max_i g_{P_m}(p_i - c) > 1`` and ``lambda_m = 19 G_m``.

Dropping a redundant half-space provably leaves the intersection ``P`` -- hence
``C``, ``G_m`` and the Gauge function -- unchanged (if face ``j`` is implied then
``a_j^T v / d_j <= max_{k != j} a_k^T v / d_k`` for every ``v`` by homogeneity).
``C`` and ``G_m`` are therefore evaluated on the full face set, so the expensive
polygon reconstruction only runs for rows that already satisfy the cheap checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import ConvexHull

from .config import GaugeScheduleConfig, PolygonGeneratorConfig
from .gauge_schedule import lambda_initial
from .halfspace_ops import HalfspaceSet, halfspace_gauge, segment_inside_length
from .star_features import StarFeatures

FAIL_LABELS = (
    "ok",
    "degenerate_star",
    "degenerate_star_hull",
    "normal_gap",
    "center_outside_hull",
    "nonpositive_offset",
    "empty_intersection",
    "degenerate_polygon",
    "collision_too_small",
    "collision_too_large",
    "gauge_not_exceeded",
    "non_finite",
    "max_attempts_exceeded",
)
FAIL_OK, F_STAR, F_HULL, F_GAP, F_CENTRE, F_OFFSET = 0, 1, 2, 3, 4, 5
F_EMPTY, F_DEGEN, F_C_LOW, F_C_HIGH, F_GAUGE, F_NAN, F_MAXATT = 6, 7, 8, 9, 10, 11, 12


@dataclass
class PolygonBatch:
    """Generated polygons plus every quantity the reports need."""

    hs: HalfspaceSet  # active faces only, padded to max_edges
    collision_ratio: np.ndarray  # (B,)
    max_gauge: np.ndarray  # (B,)
    lambda_initial: np.ndarray  # (B,)
    area: np.ndarray  # (B,)
    inradius: np.ndarray  # (B,)  min_j d_j (inscribed radius around c)
    n_vertices: np.ndarray  # (B,)
    edge_count: np.ndarray  # (B,)  effective edges after redundancy removal
    cut_mask: np.ndarray  # (B, M) active faces that cut into the star
    attempts: np.ndarray  # (B,)
    valid: np.ndarray  # (B,)
    failure: np.ndarray  # (B,) int label, see FAIL_LABELS
    vertices: list[np.ndarray] = field(default_factory=list)
    n_faces: np.ndarray | None = None  # (B,) drawn face count m before redundancy removal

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
            n_faces=None if self.n_faces is None else self.n_faces[idx],
        )

    def summary(self) -> dict:
        ok = self.valid
        return {
            "n_samples": int(len(self)),
            "n_valid": int(ok.sum()),
            "failure_rate": self.failure_rate,
            "failure_histogram": self.failure_histogram(),
            "attempts_mean": float(self.attempts.mean()) if len(self) else 0.0,
            "attempts_max": int(self.attempts.max()) if len(self) else 0,
            "collision_ratio": _stats(self.collision_ratio[ok]),
            "max_gauge": _stats(self.max_gauge[ok]),
            "lambda_initial": _stats(self.lambda_initial[ok]),
            "area_px2": _stats(self.area[ok]),
            "inradius_px": _stats(self.inradius[ok]),
            "n_faces_histogram": _hist(self.n_faces[ok]) if self.n_faces is not None else {},
            "edge_count_histogram": _hist(self.edge_count[ok]),
            "cut_faces_histogram": _hist(self.cut_mask[ok].sum(axis=1)),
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
def _hull_check(points: np.ndarray, probe: np.ndarray, margin: float) -> int:
    """0 = ok, else the failure label for "c is not strictly inside the hull"."""
    try:
        hull = ConvexHull(points)
    except Exception:
        return F_HULL
    eq = hull.equations  # [A_x, A_y, b] with A^T x + b <= 0 inside
    slack = -(eq[:, :2] @ probe + eq[:, 2])
    return FAIL_OK if float(slack.min()) >= margin else F_CENTRE


def _pairwise_vertices(normals: np.ndarray, d: np.ndarray, mask: np.ndarray):
    """Intersections of all face pairs, (B, P, 2) relative to c, plus a pair mask."""
    _b, m, _ = normals.shape
    i, j = np.triu_indices(m, 1)
    aj, ak = normals[:, i, :], normals[:, j, :]
    dj, dk = d[:, i], d[:, j]
    det = aj[:, :, 0] * ak[:, :, 1] - aj[:, :, 1] * ak[:, :, 0]
    ok = mask[:, i] & mask[:, j] & (np.abs(det) > 1e-10)
    safe = np.where(ok, det, 1.0)
    vx = (ak[:, :, 1] * dj - aj[:, :, 1] * dk) / safe
    vy = (-ak[:, :, 0] * dj + aj[:, :, 0] * dk) / safe
    return np.stack([vx, vy], axis=-1), ok


def _batch_geometry(normals: np.ndarray, d: np.ndarray, mask: np.ndarray, coord_tol: np.ndarray):
    """Reconstruct the half-space intersections of a batch (active faces, area)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        pts, pair_ok = _pairwise_vertices(normals, d, mask)
        slack = d[:, None, :] - np.einsum("bpj,bmj->bpm", pts, normals)
        feasible = pair_ok & np.where(mask[:, None, :], slack >= -coord_tol[:, None, None], True).all(axis=2)
        feasible &= np.all(np.isfinite(pts), axis=2)

        ang = np.arctan2(pts[..., 1], pts[..., 0])
        order = np.argsort(np.where(feasible, ang, np.inf), axis=1)
        pts_sorted = np.take_along_axis(pts, order[..., None], axis=1)
        feas_sorted = np.take_along_axis(feasible, order, axis=1)
        n_vert = feas_sorted.sum(axis=1)

        k = pts.shape[1]
        ar = np.arange(k)[None, :]
        nxt = np.clip(np.where(ar + 1 < n_vert[:, None], ar + 1, 0), 0, k - 1)
        p2 = np.take_along_axis(pts_sorted, nxt[..., None], axis=1)
        cross = pts_sorted[..., 0] * p2[..., 1] - pts_sorted[..., 1] * p2[..., 0]
        keep = feas_sorted & (ar < n_vert[:, None])
        area = 0.5 * np.abs(np.where(keep, cross, 0.0).sum(axis=1))

        slack_sorted = d[:, None, :] - np.einsum(
            "bpj,bmj->bpm", np.where(feas_sorted[..., None], pts_sorted, 0.0), normals
        )
        min_slack = np.where(feas_sorted[:, :, None], slack_sorted, np.inf).min(axis=1)
        active = mask & (min_slack <= coord_tol[:, None])
        d_active = np.where(active, d, np.inf)
        min_d = np.where(active.any(axis=1), d_active.min(axis=1), -np.inf)
    return area, n_vert, active, min_d, pts_sorted, feas_sorted


def generate_polygons(
    star_vertices: np.ndarray,
    features: StarFeatures,
    rng: np.random.Generator,
    cfg: PolygonGeneratorConfig | None = None,
    schedule_cfg: GaugeScheduleConfig | None = None,
) -> PolygonBatch:
    """Construct one random convex polygon per predicted star (batched)."""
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
    lo_c, hi_c = float(cfg.collision_ratio_min), float(cfg.collision_ratio_max)
    adapt_lo, adapt_hi = cfg.delta_adapt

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
    nvert_out = np.zeros(n_total, dtype=np.int64)
    ec_out = np.zeros(n_total, dtype=np.int64)
    attempts = np.zeros(n_total, dtype=np.int64)
    n_faces_out = np.zeros(n_total, dtype=np.int64)
    failure = np.full(n_total, F_STAR, dtype=np.int64)
    valid = np.zeros(n_total, dtype=bool)
    vertices_out: list[np.ndarray] = [np.zeros((0, 2)) for _ in range(n_total)]

    star_ok = np.asarray(features.valid, dtype=bool) & np.all(np.isfinite(v_all), axis=(1, 2))
    pending = star_ok.copy()
    delta_scale = np.ones(n_total)

    for _attempt in range(int(cfg.max_attempts)):
        rows = np.nonzero(pending)[0]
        if rows.size == 0:
            break
        attempts[rows] += 1
        n_row = rows.size
        v = v_all[rows]
        c0 = features.center[rows]
        scale = np.maximum(features.scale[rows], 1e-9)

        # ---- 1. sorted uniform normal directions with max angular gap < pi
        m = rng.integers(cfg.min_edges, m_max + 1, size=n_row)
        phi = np.sort(rng.uniform(0.0, 2.0 * np.pi, size=(n_row, m_max)), axis=1)
        col = np.arange(m_max)[None, :]
        edge_mask = col < m[:, None]
        gaps = np.diff(phi, axis=1)
        prefix = col[:, : m_max - 1] < (m - 1)[:, None]
        last_phi = np.take_along_axis(phi, (m - 1)[:, None], axis=1)[:, 0]
        gap_max = np.maximum(np.where(prefix, gaps, -np.inf).max(axis=1), (phi[:, 0] + 2.0 * np.pi) - last_phi)
        gap_ok = gap_max < np.pi - cfg.normal_gap_tol
        normals = np.stack([np.cos(phi), np.sin(phi)], axis=-1)

        # ---- 2. reference point near the predicted star centre
        rad = rng.uniform(0.0, cfg.center_offset_fraction, size=n_row) * scale
        ang = rng.uniform(0.0, 2.0 * np.pi, size=n_row)
        c = c0 + rad[:, None] * np.stack([np.cos(ang), np.sin(ang)], axis=1)

        # ---- 3. support values of the predicted contour vertices
        # h_j = max_i a_j^T (p_i - c)   (plan section 3.2): reduce over the *vertex*
        # axis (dim 2 of the (B, M, 10) tensor), not over the face axis.
        rel = v - c[:, None, :]
        h_support = np.einsum("bij,bmj->bmi", rel, normals).max(axis=2)

        # ---- 4. cut / clearance offsets
        n_cut = rng.integers(cfg.min_cut_edges, cfg.max_cut_edges + 1, size=n_row)
        rank = np.argsort(rng.random((n_row, m_max)), axis=1)
        cut = np.zeros((n_row, m_max), dtype=bool)
        np.put_along_axis(cut, rank, col < n_cut[:, None], axis=1)
        cut &= edge_mask
        delta = delta_scale[rows][:, None] * scale[:, None] * rng.uniform(
            cfg.cut_depth_fraction[0], cfg.cut_depth_fraction[1], size=(n_row, m_max)
        )
        mu = scale[:, None] * rng.uniform(cfg.clearance_fraction[0], cfg.clearance_fraction[1], size=(n_row, m_max))
        d = np.where(cut, h_support - delta, h_support + mu)
        gap_ok &= np.isfinite(h_support).all(axis=1)

        offset_ok = np.where(edge_mask, d > cfg.min_edge_offset_px, True).all(axis=1)

        # ---- 5. gauge values and collision ratio on the full face set
        hs_all = HalfspaceSet(normals=normals, d=np.where(edge_mask, d, 0.0), center=c, mask=edge_mask)
        inside_len, total_len = segment_inside_length(v, np.roll(v, -1, axis=1), hs_all)
        collision = 1.0 - inside_len.sum(axis=1) / np.maximum(total_len.sum(axis=1), 1e-12)
        max_gauge = halfspace_gauge(v, hs_all).max(axis=1)
        finite = np.all(np.isfinite(d), axis=1) & np.isfinite(collision) & np.isfinite(max_gauge)

        ok_window = (collision >= lo_c) & (collision <= hi_c)
        ok_gauge = max_gauge > 1.0
        cheap_ok = finite & gap_ok & offset_ok & ok_window & ok_gauge
        shallow = finite & gap_ok & offset_ok & (collision < lo_c)
        deep = finite & gap_ok & offset_ok & (collision > hi_c)
        delta_scale[rows[shallow]] = np.clip(delta_scale[rows[shallow]] * adapt_hi, 0.02, 12.0)
        delta_scale[rows[deep]] = np.clip(delta_scale[rows[deep]] * adapt_lo, 0.02, 12.0)

        # ---- 6. exact geometry only for rows that already look valid
        sel = np.nonzero(cheap_ok)[0]
        if sel.size:
            coord_tol = np.maximum(1e-9, 1e-7 * scale[sel])
            area, n_vert, active, min_d, pts_sorted, feas_sorted = _batch_geometry(
                normals[sel], d[sel], edge_mask[sel], coord_tol
            )
            edge_count = active.sum(axis=1)
            # spike guard (section 3.3): every vertex within max_vertex_radius_fraction r_m
            radius = np.linalg.norm(pts_sorted - c[sel][:, None, :], axis=2)
            max_radius = np.where(feas_sorted, radius, 0.0).max(axis=1)
            ok_geom = (
                (n_vert >= 3)
                & np.isfinite(area)
                & (area > cfg.min_area_px2)
                & (edge_count >= 3)
                & (edge_count <= m_max)
                & (min_d > cfg.min_edge_offset_px)
                & (max_radius <= cfg.max_vertex_radius_fraction * scale[sel])
            )
            for j in range(sel.size):
                g_row = rows[sel[j]]
                if not ok_geom[j]:
                    failure[g_row] = F_EMPTY if n_vert[j] < 3 else F_DEGEN
                    continue
                hull_label = _hull_check(v[sel[j]], c[sel[j]], cfg.center_margin_fraction * scale[sel[j]])
                if hull_label != FAIL_OK:
                    failure[g_row] = hull_label
                    continue
                normals_out[g_row] = normals[sel[j]]
                d_out[g_row] = np.where(active[j], d[sel[j]], 0.0)
                center_out[g_row] = c[sel[j]]
                mask_out[g_row] = active[j]
                cut_out[g_row] = cut[sel[j]] & active[j]
                C_out[g_row] = collision[sel[j]]
                G_out[g_row] = max_gauge[sel[j]]
                lam_out[g_row] = lambda_initial(float(max_gauge[sel[j]]), schedule_cfg)
                area_out[g_row] = area[j]
                inrad_out[g_row] = min_d[j]
                nvert_out[g_row] = n_vert[j]
                ec_out[g_row] = int(edge_count[j])
                n_faces_out[g_row] = int(m[sel[j]])
                vertices_out[g_row] = pts_sorted[j][feas_sorted[j]] + c[sel[j]]
                failure[g_row] = FAIL_OK
                valid[g_row] = True
                pending[g_row] = False

        # ---- 7. failure bookkeeping + cache the C-window misses
        loc = np.nonzero(~cheap_ok)[0]
        if loc.size:
            fail_now = np.full(loc.size, FAIL_OK, dtype=np.int64)
            fail_now[~finite[loc]] = F_NAN
            fail_now[finite[loc] & ~gap_ok[loc]] = F_GAP
            fail_now[finite[loc] & gap_ok[loc] & ~offset_ok[loc]] = F_OFFSET
            c_miss = finite[loc] & gap_ok[loc] & offset_ok[loc]
            fail_now[c_miss & (collision[loc] < lo_c)] = F_C_LOW
            fail_now[c_miss & (collision[loc] > hi_c)] = F_C_HIGH
            fail_now[c_miss & ok_window[loc] & ~ok_gauge[loc]] = F_GAUGE
            rest = rows[loc]
            failure[rest] = fail_now

    failure[pending] = F_MAXATT
    hs = HalfspaceSet(normals=normals_out, d=d_out, center=center_out, mask=mask_out)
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
