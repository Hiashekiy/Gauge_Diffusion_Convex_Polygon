"""Alignment-based error decomposition (repair Phase 4).

Four strictly nested, separately reported errors for two 10-vertex stars with
matching vertex order:

    raw_rmse          no alignment
    translation_rmse  centroids aligned only
    rigid_rmse        + rotation (Kabsch, det(R) = +1, no scaling)
    similarity_rmse   + uniform scale (still no reflection)

Reflections are never allowed: a mirrored star must not look "better aligned".
The quantity ``1 - similarity_rmse / raw_rmse`` is **not** an additive rotation
share; it is only "relative error reduction under a similarity fit" and is
labelled as such downstream.
"""

from __future__ import annotations

import numpy as np


def _rmse(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((p - q) ** 2, axis=1))))


def kabsch_rotation(p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, float]:
    """Rotation R (2x2, det=+1) and residual RMSE minimising ||R·p_i − q_i||.

    ``p`` and ``q`` must already be centred.
    """
    h = p.T @ q
    u, _, vt = np.linalg.svd(h)
    v = vt.T
    d = np.sign(np.linalg.det(v @ u.T))
    if d == 0:
        d = 1.0
    r = v @ np.diag([1.0, d]) @ u.T
    return r, _rmse(p @ r.T, q)


def align_and_score(pred: np.ndarray, gt: np.ndarray) -> dict:
    """All four errors plus the component diagnostics for one sample."""
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    cp = pred.mean(axis=0)
    cg = gt.mean(axis=0)
    p = pred - cp
    q = gt - cg

    raw = _rmse(pred, gt)
    trans = _rmse(p, q)

    rot, rigid = kabsch_rotation(p, q)
    aligned_rigid = p @ rot.T

    # similarity: optimal uniform scale for the rigid-aligned points
    num = float(np.sum(aligned_rigid * q))
    den = float(np.sum(aligned_rigid * aligned_rigid))
    scale = num / den if den > 1e-24 else 1.0
    similarity = _rmse(scale * aligned_rigid, q)
    rigid_no_scale = _rmse(aligned_rigid, q)

    angle = float(np.arctan2(rot[1, 0], rot[0, 0]))  # rotation angle of R
    det = float(np.linalg.det(rot))

    # component diagnostics
    centroid_error = float(np.linalg.norm(cp - cg))
    rp = np.linalg.norm(p, axis=1)
    rq = np.linalg.norm(q, axis=1)
    scale_ratio = float(rp.mean() / rq.mean()) if rq.mean() > 1e-12 else float("nan")

    def _dir_angle(a: np.ndarray, b: np.ndarray) -> float:
        ang = np.arctan2(a[1], a[0]) - np.arctan2(b[1], b[0])
        return float(np.rad2deg(np.mod(ang + np.pi, 2 * np.pi) - np.pi))

    tip_angle = _dir_angle(pred[0] - cp, gt[0] - cg)
    # the star is 5-fold symmetric: a 72° rotation maps it onto itself
    tip_angle_mod72 = float((tip_angle + 36.0) % 72.0 - 36.0)
    # principal axis (PCA) of the vertices, modulo 36° (5-fold symmetry + axis flip)
    def _principal_axis(x: np.ndarray) -> float:
        w, v = np.linalg.eigh(x.T @ x)
        vec = v[:, int(np.argmax(w))]
        return float(np.rad2deg(np.arctan2(vec[1], vec[0])))

    axis_delta = _principal_axis(p) - _principal_axis(q)
    axis_delta_mod = float((axis_delta + 18.0) % 36.0 - 18.0)

    return {
        "raw_rmse": raw,
        "translation_rmse": trans,
        "rigid_rmse": rigid_no_scale,
        "similarity_rmse": similarity,
        "rotation_deg": float(np.rad2deg(angle)),
        "abs_rotation_deg": abs(float(np.rad2deg(angle))),
        "rotation_det": det,
        "similarity_scale": scale,
        "centroid_error_px": centroid_error,
        "scale_ratio_radial": scale_ratio,
        "tip_angle_error_deg": tip_angle,
        "tip_angle_error_mod72_deg": tip_angle_mod72,
        "principal_axis_error_deg": axis_delta_mod,
        # explicitly *not* an additive decomposition: just the relative reduction
        "relative_reduction_translation": 1.0 - trans / max(raw, 1e-12),
        "relative_reduction_rigid": 1.0 - rigid_no_scale / max(raw, 1e-12),
        "relative_reduction_similarity": 1.0 - similarity / max(raw, 1e-12),
    }


ALIGNMENT_KEYS = ("raw_rmse", "translation_rmse", "rigid_rmse", "similarity_rmse",
                  "rotation_deg", "abs_rotation_deg", "rotation_det", "similarity_scale",
                  "centroid_error_px", "scale_ratio_radial", "tip_angle_error_deg",
                  "tip_angle_error_mod72_deg", "principal_axis_error_deg",
                  "relative_reduction_translation", "relative_reduction_rigid",
                  "relative_reduction_similarity")
