"""Phase A acceptance campaign: geometric verification of the gauge map.

Runs the numeric checks required by spec sections 5.1-5.6 at full scale
(>=100k forward-map points, >=10k polygons+stars), writes a JSON report and the
figures used in ``REPORT.md``.

Usage
-----
    python -m experiments.gauge_polygon_star.evaluation.geometry_tests
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from ..geometry.gauge import InverseMapDomainError
from ..geometry.polygon import (
    CANVAS_SIZE,
    MAX_EDGES,
    PolygonValidationError,
    canonicalize_polygon,
)
from ..geometry.random_polygon import PROFILES, sample_polygon
from ..geometry.star_generator import RHO, StarGenerationError, generate_star
from ..geometry.validation import (
    check_forward_map,
    check_gauge_homogeneity,
    check_gauge_membership,
    check_inverse_rejection,
    check_inverse_jacobian,
    check_jacobian,
    check_roundtrip,
    check_star,
    numeric_jacobian,
)
from ..utils import dump_json, git_sha, make_run_dir, OUTPUT_DIR, python_environment

DEFAULT_CANVAS = CANVAS_SIZE


# --------------------------------------------------------------------------
# 5.1 polygon validation
# --------------------------------------------------------------------------
def validation_campaign() -> dict:
    square = [[20.0, 20.0], [100.0, 20.0], [100.0, 100.0], [20.0, 100.0]]
    cases = []
    t0 = time.perf_counter()

    def record(name, verts, expect_reason=None, expect_meta=None):
        try:
            poly = canonicalize_polygon(verts)
            outcome = {
                "case": name,
                "accepted": True,
                "edge_count": poly.m,
                "area": poly.area(),
                "inradius": poly.to_halfspaces().inradius,
                "was_reversed": poly.was_reversed,
                "n_duplicates_removed": poly.n_duplicates_removed,
                "n_collinear_removed": poly.n_collinear_removed,
                "expected_reason": expect_reason,
                "pass": expect_reason is None,
            }
            if expect_meta:
                outcome["pass"] = all(outcome.get(k) == v for k, v in expect_meta.items())
        except PolygonValidationError as exc:
            outcome = {
                "case": name,
                "accepted": False,
                "reason": exc.reason,
                "expected_reason": expect_reason,
                "pass": expect_reason == exc.reason,
                "detail": exc.detail,
            }
        cases.append(outcome)

    record("ccw_square", square, None, {"edge_count": 4, "was_reversed": False})
    record("cw_square_reversed", square[::-1], None, {"edge_count": 4, "was_reversed": True})
    record("closing_vertex", square + [square[0]], None, {"edge_count": 4})
    record("duplicate_vertices", [square[0], square[0]] + square[1:], None, {"edge_count": 4})
    record("redundant_collinear", [[20, 20], [60, 20], [100, 20], [100, 100], [20, 100]], None,
           {"edge_count": 4, "n_collinear_removed": 1})
    record("l_shape_non_convex", [[20, 20], [100, 20], [100, 100], [70, 100], [70, 60], [20, 60]],
           "non_convex")
    record("bowtie_self_intersecting", [[20, 20], [100, 100], [100, 20], [20, 100]],
           "self_intersecting")
    record("outside_canvas_right", [[20, 20], [140, 20], [140, 100], [20, 100]], "out_of_canvas")
    record("outside_canvas_negative", [[-2, 20], [100, 20], [100, 100], [-2, 100]], "out_of_canvas")
    record("collinear_degenerate", [[20, 20], [60, 60], [100, 100]], "degenerate_area")
    record("two_points", [[20, 20], [100, 100]], "too_few_vertices")
    record("tiny_square", [[60, 60], [61, 60], [61, 61], [60, 61]], "area_too_small")
    record("non_finite", [[20, 20], [np.nan, 20], [100, 100], [20, 100]], "non_finite")
    # a convex 32-gon touching the canvas edge must be accepted
    ang = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    r32 = 62.0 + 2.0 * np.sin(3 * ang)
    v32 = np.stack([64 + r32 * np.cos(ang), 64 + r32 * np.sin(ang)], axis=1)
    record("convex_32gon", v32, None, {"edge_count": 32})
    # 33 edges exceeds the supported range
    ang33 = np.linspace(0, 2 * np.pi, 33, endpoint=False)
    v33 = np.stack([64 + 62 * np.cos(ang33), 64 + 62 * np.sin(ang33)], axis=1)
    record("convex_33gon", v33, "too_many_edges")
    # near-edge but inside
    record("touching_edges", [[0, 0], [128, 0], [128, 40], [0, 70]], None, {"edge_count": 4})

    n_pass = sum(1 for c in cases if c["pass"])
    return {
        "cases": cases,
        "n_cases": len(cases),
        "n_pass": n_pass,
        "all_pass": n_pass == len(cases),
        "max_edges_supported": MAX_EDGES,
        "runtime_s": time.perf_counter() - t0,
        "no_silent_hull_substitution": all(
            c["pass"] for c in cases if c["expected_reason"] in {"non_convex", "self_intersecting"}
        ),
    }


# --------------------------------------------------------------------------
# 5.2 / 5.3 / 5.4 / 5.5 numeric campaigns
# --------------------------------------------------------------------------
def _representative_polygons(n_each: int = 4) -> list:
    rng = np.random.default_rng(2024)
    polys = [canonicalize_polygon([[20, 24], [78, 12], [112, 42], [102, 98], [62, 116], [18, 88]])]
    for profile in ("train", "test", "ood"):
        got = 0
        while got < n_each:
            p = sample_polygon(rng, PROFILES[profile])
            if p is not None:
                polys.append(p)
                got += 1
    return polys


def gauge_campaign(polys, n_points_membership: int = 20000, n_points_map: int = 20000) -> dict:
    rng = np.random.default_rng(7)
    membership = {"n_points_total": 0, "mismatch_decisive": 0, "max_g_inside": -np.inf}
    homogeneity = {"max_rel_err": 0.0, "n_tests": 0}
    forward = {"n_points_total": 0, "max_violation_px": 0.0, "n_over_tolerance": 0,
               "max_gauge_after": -np.inf, "min_margin_px": np.inf}
    t_fwd = 0.0
    ks = np.array([0.0, 1e-8, 0.25, 1.0, 2.0, 5.0, 50.0, 1e3])
    for poly in polys:
        hs, gauge = poly.to_halfspaces(), poly.to_gauge()
        pts = rng.uniform(-0.6 * CANVAS_SIZE, 1.6 * CANVAS_SIZE, size=(n_points_membership, 2))
        res = check_gauge_membership(hs, gauge, pts)
        membership["n_points_total"] += res["n_points"]
        membership["mismatch_decisive"] += res["mismatch_decisive"]
        membership["max_g_inside"] = max(membership["max_g_inside"], res["g_max_inside"])
        for _ in range(50):
            v = rng.normal(size=2) * rng.uniform(0.1, 60.0)
            h = check_gauge_homogeneity(gauge, v, ks)
            homogeneity["max_rel_err"] = max(homogeneity["max_rel_err"], h["max_rel_err"])
            homogeneity["n_tests"] += 1

        z = np.concatenate([
            rng.uniform(-1e3, 1e3, size=(n_points_map, 2)),
            poly.vertices + rng.normal(scale=1e-6, size=poly.vertices.shape),
            gauge.center + rng.normal(scale=1e-9, size=(100, 2)),
        ])
        t0 = time.perf_counter()
        fw = check_forward_map(hs, gauge, z)
        t_fwd += time.perf_counter() - t0
        forward["n_points_total"] += fw["n_points"]
        forward["max_violation_px"] = max(forward["max_violation_px"], fw["violations_px"]["max"])
        forward["n_over_tolerance"] += fw["n_over_tolerance"]
        forward["max_gauge_after"] = max(forward["max_gauge_after"], fw["max_gauge_after_forward"])
        forward["min_margin_px"] = min(forward["min_margin_px"], fw["min_margin_px"])
    membership["max_g_inside"] = float(membership["max_g_inside"])
    forward["max_violation_norm"] = forward["max_violation_px"] / CANVAS_SIZE
    forward["runtime_s"] = t_fwd
    return {"membership": membership, "homogeneity": homogeneity, "forward_map": forward}


def roundtrip_campaign(polys, n_per_poly: int = 4000) -> dict:
    rng = np.random.default_rng(8)
    agg = {"n_points": 0, "fwd_inv_abs_max": 0.0, "fwd_inv_rel_max": 0.0,
           "inv_fwd_abs_max": 0.0, "inv_fwd_rel_max": 0.0, "n_roundtrip_failures": 0}
    rejection = {"n_tested": 0, "n_expected_reject": 0, "n_rejected_correctly": 0, "n_leaked_invalid": 0}
    for poly in polys:
        gauge = poly.to_gauge()
        dirs = rng.normal(size=(n_per_poly, 2))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        r = gauge.hs.ray_distances(dirs)
        t = rng.uniform(0.0, 0.85, size=n_per_poly) ** 0.5
        x = gauge.center + (t * r)[:, None] * dirs
        z = rng.normal(scale=40.0, size=(n_per_poly, 2))
        res = check_roundtrip(gauge, x, z)
        agg["n_points"] += res["n_points"]
        agg["fwd_inv_abs_max"] = max(agg["fwd_inv_abs_max"], res["fwd_inv_abs_err"]["max"])
        agg["fwd_inv_rel_max"] = max(agg["fwd_inv_rel_max"], res["fwd_inv_rel_err"]["max"])
        agg["inv_fwd_abs_max"] = max(agg["inv_fwd_abs_max"], res["inv_fwd_abs_err"]["max"])
        agg["inv_fwd_rel_max"] = max(agg["inv_fwd_rel_max"], res["inv_fwd_rel_err"]["max"])
        agg["n_roundtrip_failures"] += int(res["fwd_inv_abs_err"]["max"] > 1e-6 * CANVAS_SIZE)
        rej = check_inverse_rejection(gauge, poly.to_halfspaces(), rng, n=800)
        for k in rejection:
            rejection[k] += rej[k]
    agg["fwd_inv_abs_max_norm"] = agg["fwd_inv_abs_max"] / CANVAS_SIZE
    return {"roundtrip": agg, "inverse_rejection": rejection}


def jacobian_campaign(polys, n_per_poly: int = 2000) -> dict:
    rng = np.random.default_rng(9)
    agg = {"n_points": 0, "n_used": 0, "rel_err_max": 0.0, "rel_err_mean": 0.0,
           "abs_err_max": 0.0, "det_rel_err_max": 0.0, "det_numeric_rel_err_max": 0.0}
    inv = {"n_used": 0, "rel_err_max": 0.0, "det_rel_err_max": 0.0}
    samples = []
    for poly in polys:
        gauge = poly.to_gauge()
        z = rng.uniform(-0.6 * CANVAS_SIZE, 1.6 * CANVAS_SIZE, size=(n_per_poly, 2))
        res = check_jacobian(gauge, z)
        agg["n_points"] += res["n_points"]
        agg["n_used"] += res["n_points_used"]
        agg["rel_err_max"] = max(agg["rel_err_max"], res["jac_rel_err"]["max"])
        agg["abs_err_max"] = max(agg["abs_err_max"], res["jac_abs_err"]["max"])
        agg["det_rel_err_max"] = max(agg["det_rel_err_max"], res["det_vs_formula_rel"]["max"])
        agg["det_numeric_rel_err_max"] = max(
            agg["det_numeric_rel_err_max"], res["det_numeric_vs_formula_rel"]["max"]
        )
        agg["rel_err_mean"] = max(agg["rel_err_mean"], res["jac_rel_err"]["mean"])
        ri = check_inverse_jacobian(gauge, z)
        inv["n_used"] += ri["n_points_used"]
        inv["rel_err_max"] = max(inv["rel_err_max"], ri["jac_rel_err"]["max"])
        inv["det_rel_err_max"] = max(inv["det_rel_err_max"], ri["det_vs_formula_rel"]["max"])
        if len(samples) < 3000:
            v = z[:20] - gauge.center
            gap = np.atleast_1d(gauge.face_gaps(v))
            g = np.atleast_1d(gauge.gauge(v))
            ok = gap / np.maximum(np.abs(g), 1e-12) > 1e-2
            zz = z[:20][ok]
            if len(zz):
                a = gauge.jacobian_forward(zz)
                n = numeric_jacobian(gauge.forward, zz, 1e-4)
                samples.append(np.concatenate([a.reshape(-1, 4), n.reshape(-1, 4)], axis=1))
    agg["scatter"] = np.concatenate(samples, axis=0) if samples else np.zeros((0, 8))
    return {"forward": agg, "inverse": inv}


def star_campaign(n_polygons: int = 10000, profiles=("train", "test", "ood"), seed: int = 10) -> dict:
    """Spec 5.6: >=10,000 valid convex polygons with their target stars."""
    rng = np.random.default_rng(seed)
    agg = {
        "n_polygons": 0,
        "n_rejected_polygon": 0,
        "n_rejected_star": 0,
        "reject_reasons": {},
        "max_vertex_violation_px": 0.0,
        "max_outline_violation_px": 0.0,
        "max_interior_violation_px": 0.0,
        "min_vertex_margin_px": np.inf,
        "max_vertex_gauge": 0.0,
        "max_radius_ratio_err": 0.0,
        "ordering_failures": 0,
        "alternation_failures": 0,
        "outer_radius_min": np.inf,
        "edge_counts": {},
        "latent_norm_max": 0.0,
        "min_gauge_complement": np.inf,
        "n_latent_precheck_failures": 0,
    }
    alpha_theta = []
    t0 = time.perf_counter()
    attempts = 0
    while agg["n_polygons"] < n_polygons and attempts < n_polygons * 20:
        attempts += 1
        profile = profiles[attempts % len(profiles)]
        poly = sample_polygon(rng, PROFILES[profile])
        if poly is None:
            agg["n_rejected_polygon"] += 1
            agg["reject_reasons"]["polygon_sampling"] = agg["reject_reasons"].get("polygon_sampling", 0) + 1
            continue
        hs, gauge = poly.to_halfspaces(), poly.to_gauge()
        theta = float(rng.uniform(0, 2 * np.pi))
        alpha = float(rng.uniform(0.55, 0.85))
        try:
            star = generate_star(gauge, theta, alpha)
        except StarGenerationError as exc:
            agg["n_rejected_star"] += 1
            agg["reject_reasons"][exc.reason] = agg["reject_reasons"].get(exc.reason, 0) + 1
            continue
        res = check_star(hs, gauge, star, rng, outline_samples_per_edge=20, interior_samples=200)
        agg["n_polygons"] += 1
        agg["max_vertex_violation_px"] = max(agg["max_vertex_violation_px"], res["vertex_violation_px"])
        agg["max_outline_violation_px"] = max(agg["max_outline_violation_px"], res["outline_violation_px"])
        agg["max_interior_violation_px"] = max(agg["max_interior_violation_px"], res["interior_violation_px"])
        agg["min_vertex_margin_px"] = min(agg["min_vertex_margin_px"], res["min_vertex_margin_px"])
        agg["max_vertex_gauge"] = max(agg["max_vertex_gauge"], res["max_vertex_gauge"])
        agg["max_radius_ratio_err"] = max(agg["max_radius_ratio_err"], res["radius_ratio_err"])
        agg["ordering_failures"] += int(not res["ordering_ok"])
        agg["alternation_failures"] += int(not res["alternation_ok"])
        agg["outer_radius_min"] = min(agg["outer_radius_min"], star.outer_radius)
        agg["edge_counts"][str(poly.m)] = agg["edge_counts"].get(str(poly.m), 0) + 1
        # inverse map (latent) sanity: strictly inside star vertices
        g_star = np.atleast_1d(gauge.gauge_points(star.vertices))
        agg["min_gauge_complement"] = min(agg["min_gauge_complement"], float((1.0 - g_star).min()))
        try:
            latent = gauge.inverse(star.vertices)
        except InverseMapDomainError:
            agg["n_latent_precheck_failures"] += 1
            continue
        agg["latent_norm_max"] = max(agg["latent_norm_max"], float(np.linalg.norm(latent, axis=1).max()))
        if len(alpha_theta) < 4000:
            alpha_theta.append([theta, alpha])
    agg["runtime_s"] = time.perf_counter() - t0
    agg["min_vertex_margin_px"] = float(agg["min_vertex_margin_px"])
    agg["outer_radius_min"] = float(agg["outer_radius_min"])
    agg["min_gauge_complement"] = float(agg["min_gauge_complement"])
    agg["max_vertex_gauge"] = float(agg["max_vertex_gauge"])
    agg["rho"] = RHO
    agg["stars_all_inside"] = (
        agg["max_vertex_violation_px"] == 0.0
        and agg["max_outline_violation_px"] == 0.0
        and agg["max_interior_violation_px"] == 0.0
    )
    agg["_alpha_theta"] = np.asarray(alpha_theta)
    return agg


# --------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase A geometric acceptance campaign")
    ap.add_argument("--outdir", type=str, default=None)
    ap.add_argument("--star-polygons", type=int, default=10000)
    ap.add_argument("--quick", action="store_true", help="small run for smoke testing")
    args = ap.parse_args(argv)

    outdir = Path(args.outdir) if args.outdir else make_run_dir(OUTPUT_DIR / "phase_a", "geometry_tests")
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"[phase A] output -> {outdir}")
    t_start = time.perf_counter()

    polys = _representative_polygons(4)
    report = {
        "git_sha": git_sha(),
        "environment": python_environment(),
        "canvas_size": CANVAS_SIZE,
        "rho": RHO,
        "n_representative_polygons": len(polys),
    }

    print("[1/6] polygon validation ...")
    report["polygon_validation"] = validation_campaign()
    print(f"      {report['polygon_validation']['n_pass']}/{report['polygon_validation']['n_cases']} cases pass")

    print("[2/6] gauge membership / homogeneity / forward map ...")
    report["gauge"] = gauge_campaign(polys)
    print(f"      forward points: {report['gauge']['forward_map']['n_points_total']}, "
          f"max violation (norm): {report['gauge']['forward_map']['max_violation_norm']:.3e}")

    print("[3/6] roundtrip + inverse rejection ...")
    report["roundtrip"] = roundtrip_campaign(polys)
    print(f"      max |F(F^-1(x))-x| = {report['roundtrip']['roundtrip']['fwd_inv_abs_max']:.3e} px")

    print("[4/6] jacobian ...")
    report["jacobian"] = jacobian_campaign(polys)
    print(f"      max rel err analytic vs FD = {report['jacobian']['forward']['rel_err_max']:.3e}")

    print("[5/6] star campaign ...")
    n_stars = 2000 if args.quick else args.star_polygons
    stars = star_campaign(n_stars)
    alpha_theta = stars.pop("_alpha_theta", None)
    report["star"] = stars
    print(f"      {stars['n_polygons']} stars, all inside = {stars['stars_all_inside']}, "
          f"latent |z| max = {stars['latent_norm_max']:.1f}")

    print("[6/6] figures ...")
    from .visualize import (
        figure_gauge_field,
        figure_jacobian_check,
        figure_polygon_gallery,
        figure_star_gallery,
    )

    figdir = outdir / "figures"
    figure_polygon_gallery(polys, figdir / "polygons_and_incircles.png")
    figure_gauge_field(polys[0], figdir / "gauge_field_and_forward_map.png")
    figure_star_gallery(polys, figdir / "star_examples.png", alpha_theta)
    figure_jacobian_check(report["jacobian"]["forward"]["scatter"],
                          figdir / "jacobian_analytic_vs_finite_difference.png")

    scatter = report["jacobian"]["forward"].pop("scatter")
    report["jacobian"]["forward"]["scatter_points"] = int(scatter.shape[0])
    report["runtime_s"] = time.perf_counter() - t_start
    report["outdir"] = str(outdir)

    # acceptance verdict
    verdict = {
        "A1_gauge_matches_halfspaces": report["gauge"]["membership"]["mismatch_decisive"] == 0,
        "A2_forward_map_strictly_inside": report["gauge"]["forward_map"]["n_over_tolerance"] == 0,
        "A3_inverse_stable": (
            report["roundtrip"]["roundtrip"]["fwd_inv_abs_max_norm"] < 1e-9
            and report["roundtrip"]["roundtrip"]["inv_fwd_rel_max"] < 1e-9
        ),
        "A4_jacobian_matches_fd": report["jacobian"]["forward"]["rel_err_max"] < 1e-6,
        "A5_det_formula_holds": report["jacobian"]["forward"]["det_rel_err_max"] < 1e-9,
        "A6_stars_inside": report["star"]["stars_all_inside"],
        "A7_polygon_validation": report["polygon_validation"]["all_pass"],
        "A8_no_silent_hull": report["polygon_validation"]["no_silent_hull_substitution"],
    }
    report["verdict"] = verdict
    report["verdict_all_pass"] = all(verdict.values())
    dump_json(report, outdir / "geometry_tests.json")
    print("\n=== Phase A verdict ===")
    for k, v in verdict.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    print(f"  report: {outdir / 'geometry_tests.json'}  ({report['runtime_s']:.1f}s)")
    return 0 if report["verdict_all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
