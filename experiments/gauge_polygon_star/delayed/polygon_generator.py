"""凸多边形生成器（v3 方案 §5，同一生成器用于训练 / 推理 / 评估）。

构造链条（确定性，无事后拒绝采样）::

    法向 a_j : m ~ U{5..10} 个分层法向，循环角间隙 < pi
    参考点 c : 顶点均值 + 受检小偏移（偏移后必须仍在预测星凸包内）
    支撑 h_j : max_i a_j^T (x_i - c)          —— 预测星在该法向上的支撑距离
    初始偏移 : d_j = h_j + mu_j, mu_j ~ U(0.05, 0.20) * r   （P_0 必然包含整颗星）
    切入边 K : 随机 1~3 条边，d_j(tau) = (1 - tau) h_j      （方案 §5.2.5）
    切入深度 : 精确弧长碰撞比 C(tau) 关于 tau 单调不减，二分求解 C(tau) = C* = 0.22
               （方案 §5.2.6 / §5.2.7），实际比例必须落在 [0.15, 0.30]

方案 §5.2.9 要求记录的统计量都在 :class:`PolygonBatch` 上：``collision_ratio``、
``num_cut_edges``、``cut_depth_tau``、``center_offset_ratio``、``area_ratio`` 以及
触发星有效率 / 构造成功率 / 碰撞目标达成率。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .halfspace_ops import (
    HalfspaceSet,
    halfspace_gauge,
    halfspace_margin,
    segment_inside_length,
)

FAIL_OK = 0
F_STAR = 1  # invalid_trigger_star      —— 触发星本身就无效（不构造）
F_STAR_GEOM = 2  # degenerate_star_geometry
F_GAP = 3  # normal_gap
F_CENTRE = 4  # center_outside_hull
F_OFFSET = 5  # nonpositive_offset
F_NAN = 6  # non_finite
F_EMPTY = 7  # empty_intersection
F_DEGEN = 8  # degenerate_polygon
F_COLLISION = 9  # collision_target_unreachable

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
    "collision_target_unreachable",
)
#: 触发星本身的问题不算“构造数值失败”（方案 §5.3）
NUMERIC_FAILURE_LABELS = frozenset(FAIL_LABELS[2:])


@dataclass
class PolygonBatch:
    """一批多边形 + 构造诊断量（方案 §5.2.9）。"""

    hs: HalfspaceSet
    valid: np.ndarray
    failure: np.ndarray
    trigger_valid: np.ndarray
    collision_target: float  # (,) C*
    mu: np.ndarray  # (B, M) 随机松弛（非切入边）
    h_pred: np.ndarray  # (B, M) 预测支撑距离
    radius: np.ndarray  # (B,)   r_m
    area: np.ndarray  # (B,)
    inradius: np.ndarray  # (B,)
    n_vertices: np.ndarray  # (B,)
    edge_count: np.ndarray  # (B,)  实际活跃面数
    n_faces: np.ndarray  # (B,)  生成的法向个数
    center_offset_ratio: np.ndarray  # (B,)
    area_ratio: np.ndarray  # (B,)   area / r^2
    collision_ratio: np.ndarray  # (B,) 实际轮廓碰撞比例 C(tau)
    num_cut_edges: np.ndarray  # (B,) 最终切入边数量
    cut_depth_tau: np.ndarray  # (B,) 最终切入深度
    pred_gauge_max: np.ndarray  # (B,) max_i g_P(x_i^pred)，切入后可以 > 1
    vertices: list[np.ndarray] = field(default_factory=list)
    #: 验收区间 ``[min, max]``（与 ``collision_target`` 一起进 summary）
    collision_ratio_min: float = 0.15
    collision_ratio_max: float = 0.30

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
            collision_target=self.collision_target,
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
            collision_ratio=self.collision_ratio[idx],
            num_cut_edges=self.num_cut_edges[idx],
            cut_depth_tau=self.cut_depth_tau[idx],
            pred_gauge_max=self.pred_gauge_max[idx],
            vertices=[self.vertices[i] for i in idx],
        )

    def summary(self) -> dict:
        n = len(self)
        trig = int(self.trigger_valid.sum())
        ok = self.valid
        numeric_fail = np.isin(self.failure[~self.trigger_valid], list(NUMERIC_FAILURE_LABELS))
        in_range = (
            (self.collision_ratio[ok] >= self.collision_ratio_min)
            & (self.collision_ratio[ok] <= self.collision_ratio_max)
        )
        return {
            "n": n,
            "trigger_star_valid": trig,
            "trigger_star_valid_rate": float(trig / n) if n else 0.0,
            "polygon_valid": int(ok.sum()),
            "polygon_valid_rate": float(ok.sum() / trig) if trig else 0.0,
            "construction_numeric_failure": int(numeric_fail.sum()),
            "failure_histogram": self.failure_histogram(),
            "excluded_from_polygon_denominator": int(n - trig),
            "collision_target": float(self.collision_target),
            "collision_target_rate": float(in_range.mean()) if ok.any() else 0.0,
            "collision_ratio": _stats(self.collision_ratio[ok]),
            "num_cut_edges": _hist(self.num_cut_edges[ok]),
            "cut_depth_tau": _stats(self.cut_depth_tau[ok]),
            "n_faces_histogram": _hist(self.n_faces[ok]),
            "edge_count_histogram": _hist(self.edge_count[ok]),
            "slack_ratio": _stats(self.mu[ok] / np.maximum(self.radius[ok, None], 1e-12)),
            "support_ratio": _stats((self.h_pred[ok] / np.maximum(self.radius[ok, None], 1e-12))),
            "center_offset_ratio": _stats(self.center_offset_ratio[ok]),
            "polygon_area_ratio": _stats(self.area_ratio[ok]),
            "pred_gauge_max": _stats(self.pred_gauge_max[ok]),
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
    """``probe`` 在外尖五边形（偶数顶点）内的有符号距离 (B,)。

    偶数顶点是外尖，其凸包包含于全部十个顶点的凸包，故此处为正即可证明
    ``probe`` 严格位于完整凸包内部（保守判据，避免逐行 ``ConvexHull``）。
    """
    pent = np.asarray(points)[:, ::2]
    edge = np.roll(pent, -1, axis=1) - pent
    rel = np.asarray(probe)[:, None, :] - pent
    cross = edge[..., 0] * rel[..., 1] - edge[..., 1] * rel[..., 0]
    orient = np.sign(cross.sum(axis=1, keepdims=True))
    orient = np.where(orient == 0.0, 1.0, orient)
    return (orient * cross).min(axis=1)


def _spread_ratio(points: np.ndarray) -> np.ndarray:
    """顶点协方差 ``sqrt(lambda_min / lambda_max)``，共线/塌缩时为 0。"""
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


def _collision_ratio(points, normals, center, d, mask) -> np.ndarray:
    """轮廓落在 P 外的弧长比例 C = 1 - sum L_in / sum L（方案 §5.2.6，精确求交）。"""
    hs = HalfspaceSet(normals=normals, d=d, center=center, mask=mask)
    inside, total = segment_inside_length(points, np.roll(points, -1, axis=1), hs)
    return 1.0 - np.maximum(inside.sum(axis=1), 0.0) / np.maximum(total.sum(axis=1), 1e-12)


def _offsets(h, d_free, cut, tau):
    """切入边 ``d_j(tau) = (1 - tau) h_j``，其余边保持 ``h_j + mu_j``。"""
    return np.where(cut, (1.0 - tau[:, None]) * h, d_free)


def _solve_cut_depth(points, normals, mask, h, d_free, center, radius, rng, cfg):
    """随机初始切入边 + 逐步加边 + 对 tau 二分，使 C(tau) 命中目标（§5.2.7）。"""
    n, m_max = h.shape
    n_active = mask.sum(axis=1)
    prio = np.where(mask, rng.uniform(size=(n, m_max)), np.inf)
    order = np.argsort(prio, axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(m_max), (n, m_max)), axis=1)

    k = np.minimum(rng.integers(cfg.min_cut_edges, cfg.max_cut_edges + 1, size=n), n_active)
    d_min = np.maximum(cfg.min_offset_rel * radius, 1e-9)

    cut = mask & (rank < k[:, None])
    hmin = np.where(cut, h, np.inf).min(axis=1)
    tau_max = np.clip(1.0 - d_min / np.maximum(hmin, 1e-12), 0.0, 1.0)
    c_hi = _collision_ratio(points, normals, center, _offsets(h, d_free, cut, tau_max), mask)

    # 初始切入边不足以达到目标时，逐条加边（不重新随机整套多边形）
    while True:
        short = (c_hi < cfg.collision_target) & (k < n_active)
        if not np.any(short) or cfg.max_cut_edges >= m_max:
            break
        k = np.where(short, k + 1, k)
        cut = mask & (rank < k[:, None])
        hmin = np.where(cut, h, np.inf).min(axis=1)
        tau_max = np.clip(1.0 - d_min / np.maximum(hmin, 1e-12), 0.0, 1.0)
        c_hi = _collision_ratio(points, normals, center, _offsets(h, d_free, cut, tau_max), mask)
        if np.all(k >= n_active):
            break

    reachable = c_hi >= cfg.collision_target
    lo = np.zeros(n)
    hi = tau_max
    for _ in range(cfg.bisection_iters):
        mid = 0.5 * (lo + hi)
        c_mid = _collision_ratio(points, normals, center, _offsets(h, d_free, cut, mid), mask)
        below = c_mid < cfg.collision_target
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    tau = 0.5 * (lo + hi)
    d = _offsets(h, d_free, cut, tau)
    return cut, tau, d, reachable, hmin


def _reconstruct(normals: np.ndarray, d: np.ndarray, mask: np.ndarray, center: np.ndarray,
                 tol: np.ndarray):
    """float64 下恢复半空间交的顶点（成对求交 + 可行性 + 极角排序）。"""
    _b, m, _ = normals.shape
    i, j = np.triu_indices(m, 1)
    aj, ak = normals[:, i, :], normals[:, j, :]
    dj, dk = d[:, i], d[:, j]
    det = aj[:, :, 0] * ak[:, :, 1] - aj[:, :, 1] * ak[:, :, 0]
    ok = mask[:, i] & mask[:, j] & (np.abs(det) > 1e-12)
    safe = np.where(ok, det, 1.0)
    vx = (ak[:, :, 1] * dj - aj[:, :, 1] * dk) / safe
    vy = (-ak[:, :, 0] * dj + aj[:, :, 0] * dk) / safe
    pts = np.stack([vx, vy], axis=-1)  # 相对参考点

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
) -> PolygonBatch:
    """每个预测星构造一个切入它的凸多边形（批量、确定性）。"""
    from .config import PolygonGeneratorConfig

    cfg = cfg or PolygonGeneratorConfig()
    if not cfg.deterministic_seed:  # pragma: no cover - 可复现性逃生舱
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
    collision_out = np.full(n_total, np.nan)
    tau_out = np.full(n_total, np.nan)
    ncut_out = np.zeros(n_total, dtype=np.int64)
    pred_gauge = np.full(n_total, np.nan)
    nvert_out = np.zeros(n_total, dtype=np.int64)
    ec_out = np.zeros(n_total, dtype=np.int64)
    n_faces_out = np.zeros(n_total, dtype=np.int64)
    failure = np.full(n_total, F_STAR, dtype=np.int64)
    valid = np.zeros(n_total, dtype=bool)
    vertices_out: list[np.ndarray] = [np.zeros((0, 2)) for _ in range(n_total)]

    # ---- 触发星本身的健全性（不算构造失败，方案 §5.3）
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
    failure[trigger_valid & ~star_geom_ok] = F_STAR_GEOM
    pending = np.nonzero(trigger_valid & star_geom_ok)[0]

    if pending.size:
        n_row = pending.size
        v = v_all[pending]
        center0 = center0_all[pending]
        radius = radius_all[pending]

        # ---- 分层法向（§5.2.2）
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
        # padding 列用有限哨兵推到末尾，避免 inf - inf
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

        # ---- 参考点：均值 + 受检偏移（§5.2.3）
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

        # ---- 支撑距离 + 非负随机松弛（§5.2.4）
        rel = v - center[:, None, :]
        h = np.einsum("bkj,bmj->bkm", rel, normals).max(axis=1)  # (n_row, m_max)
        mu = rng.uniform(cfg.slack_fraction[0], cfg.slack_fraction[1],
                         size=(n_row, m_max)) * radius[:, None]
        d_free = np.where(edge_mask, h + mu, h)

        support_bad = np.where(edge_mask, h <= 0.0, False).any(axis=1)
        not_finite = ~np.isfinite(h).all(axis=1) | ~np.isfinite(d_free).all(axis=1)
        base_bad = not_finite | (~gap_ok) | support_bad | center_bad
        failure[pending[not_finite]] = F_NAN
        failure[pending[~not_finite & ~gap_ok]] = F_GAP
        failure[pending[~not_finite & gap_ok & center_bad]] = F_CENTRE
        failure[pending[~not_finite & gap_ok & ~center_bad & support_bad]] = F_OFFSET

        good = ~base_bad
        if np.any(good):
            src = np.nonzero(good)[0]
            # ---- 切入边 + tau 二分（§5.2.5 - §5.2.7）
            cut, tau, d, reachable, hmin = _solve_cut_depth(
                v[src], normals[src], edge_mask[src], h[src], d_free[src],
                center[src], radius[src], rng, cfg,
            )
            rows = pending[src]
            failure[rows[~reachable]] = F_COLLISION

            tol = np.maximum(1e-9, 1e-7 * radius[src])
            area, n_vert, verts_abs, feas, active, max_radius = _reconstruct(
                normals[src], d, edge_mask[src], center[src], tol,
            )
            scene_r = radius[src]
            geom_ok = (
                (n_vert >= 3)
                & np.isfinite(area)
                & (area > cfg.area_rel_floor * scene_r**2)
                & (active.sum(axis=1) >= 3)
                & (max_radius <= cfg.max_vertex_radius_fraction * scene_r)
            )
            collision = _collision_ratio(v[src], normals[src], center[src], d, edge_mask[src])
            in_range = (
                (collision >= cfg.collision_ratio_min)
                & (collision <= cfg.collision_ratio_max)
            )
            failure[rows[(n_vert >= 3) & ~np.isfinite(area)]] = F_NAN
            failure[rows[(n_vert >= 3) & np.isfinite(area) & ~geom_ok]] = F_DEGEN
            failure[rows[geom_ok & ~in_range]] = F_COLLISION

            keep = np.nonzero(geom_ok & in_range)[0]
            for jj in keep:
                g_row = rows[jj]
                s = src[jj]
                normals_out[g_row] = normals[s]
                d_out[g_row] = d[jj]
                center_out[g_row] = center[s]
                mask_out[g_row] = edge_mask[s]
                mu_out[g_row] = mu[s]
                h_out[g_row] = h[s]
                area_out[g_row] = area[jj]
                inrad_out[g_row] = float(np.min(d[jj][edge_mask[s]]))
                nvert_out[g_row] = int(n_vert[jj])
                ec_out[g_row] = int(active[jj].sum())
                offset_ratio[g_row] = float(np.linalg.norm(center[s] - center0[s]) / radius[s])
                area_ratio[g_row] = float(area[jj] / radius[s] ** 2)
                collision_out[g_row] = float(collision[jj])
                tau_out[g_row] = float(tau[jj])
                ncut_out[g_row] = int(cut[jj].sum())
                n_faces_out[g_row] = int(m[s])
                vertices_out[g_row] = verts_abs[jj][feas[jj]]
                failure[g_row] = FAIL_OK
                valid[g_row] = True

    hs = HalfspaceSet(normals=normals_out, d=d_out, center=center_out, mask=mask_out)
    if np.any(valid):
        idx = np.nonzero(valid)[0]
        pred_gauge[idx] = halfspace_gauge(v_all[idx], hs.subset(idx)).max(axis=1)

    batch = PolygonBatch(
        hs=hs,
        valid=valid,
        failure=failure,
        trigger_valid=trigger_valid,
        collision_target=float(cfg.collision_target),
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
        collision_ratio=collision_out,
        num_cut_edges=ncut_out,
        cut_depth_tau=tau_out,
        pred_gauge_max=pred_gauge,
        vertices=vertices_out,
    )
    batch.collision_ratio_min = float(cfg.collision_ratio_min)
    batch.collision_ratio_max = float(cfg.collision_ratio_max)
    return batch


def generate_polygon(
    star_vertices: np.ndarray,
    features,
    rng: np.random.Generator,
    cfg=None,
) -> PolygonBatch:
    """单样本包装（B = 1）。"""
    v = np.asarray(star_vertices, dtype=np.float64)
    if v.ndim == 2:
        v = v[None]
    if len(features) != 1:
        raise ValueError("features batch size must be 1")
    return generate_polygons(v, features, rng, cfg)


def polygon_margin(star_vertices: np.ndarray, batch: PolygonBatch) -> np.ndarray:
    """预测星顶点到多边形各面的最小余量（像素），用于诊断。"""
    m = halfspace_margin(star_vertices, batch.hs)
    return m.min(axis=1) if m.ndim > 1 else m
