"""CLI inference for a user-specified convex polygon (spec section 7).

    python -m experiments.gauge_polygon_star.infer \
        --polygon-json path/to/polygon.json \
        --checkpoint path/to/checkpoint.pt \
        --theta-deg 90 --alpha 0.80 --seed 123 \
        --output outputs/user_polygon_demo/

Writes ``result.json`` (input polygon, controls, model vertices, oracle vertices,
safety check, shape errors) and ``prediction.png``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from .diffusion.methods import METHOD_LABELS
from .diffusion.sample import Bundle, load_bundle, predict_polygon
from .evaluation.metrics import safety_metrics, shape_metrics
from .evaluation.visualize import figure_prediction_grid
from .geometry.polygon import CANVAS_SIZE, PolygonValidationError, canonicalize_polygon
from .geometry.star_generator import RHO, StarGenerationError, generate_star
from .utils import dump_json, git_sha, python_environment

NON_CONVEX_MESSAGE = "当前版本只支持凸多边形 (this version only supports convex polygons)"


def load_polygon_json(path: str | Path) -> tuple[list[list[float]], float]:
    import json

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    canvas = data.get("canvas_size", [CANVAS_SIZE, CANVAS_SIZE])
    canvas_size = float(canvas[0]) if isinstance(canvas, (list, tuple)) else float(canvas)
    return data["vertices"], canvas_size


def build_polygon(vertices, canvas_size: float = CANVAS_SIZE):
    """Validate + canonicalise, with an explicit non-convex message for the demo."""
    try:
        return canonicalize_polygon(vertices, canvas_size=canvas_size)
    except PolygonValidationError as exc:
        if exc.reason == "non_convex":
            raise PolygonValidationError(
                "non_convex", NON_CONVEX_MESSAGE, exc.detail
            ) from exc
        raise


def run_inference(
    bundle: Bundle,
    poly,
    theta: float,
    alpha: float,
    seed: int = 0,
    canvas_size: float = CANVAS_SIZE,
    steps: int = 50,
) -> dict:
    """Model prediction + oracle + safety check + shape errors for one polygon."""
    gauge = poly.to_gauge()
    hs = poly.to_halfspaces()
    t0 = time.perf_counter()
    stars, decode_report = predict_polygon(
        bundle, poly, theta, alpha, steps=steps, seed=seed, canvas_size=canvas_size
    )
    t_infer = time.perf_counter() - t0
    pred = stars[0]

    oracle = None
    oracle_error = None
    try:
        star = generate_star(gauge, theta, alpha, min_radius=0.0)
        oracle = star.vertices
    except StarGenerationError as exc:
        oracle_error = exc.message

    safety = safety_metrics(hs.normals, hs.offsets, hs, gauge, pred)
    result = {
        "canvas_size": canvas_size,
        "polygon": poly.as_dict(),
        "controls": {"theta_rad": float(theta), "theta_deg": float(np.rad2deg(theta)),
                     "alpha": float(alpha), "rho": RHO},
        "model": {
            "method": bundle.method,
            "method_label": METHOD_LABELS.get(bundle.method, bundle.method),
            "checkpoint": bundle.path,
            "seed": seed,
            "ddim_steps": steps,
            "vertices": pred.tolist(),
            "decode_report": {k: v for k, v in decode_report.items() if not isinstance(v, list)},
            "inference_s": t_infer,
        },
        "safety": safety,
        "oracle_vertices": oracle.tolist() if oracle is not None else None,
        "oracle_error": oracle_error,
        "shape_vs_oracle": shape_metrics(pred, oracle) if oracle is not None else None,
        "git_sha": git_sha(),
        "environment": python_environment(),
    }
    return result


def save_result(result: dict, outdir: str | Path, stem: str = "result") -> dict:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    json_path = dump_json(result, outdir / f"{stem}.json")
    png_path = render_result(result, outdir / f"{stem}.png")
    return {"json": str(json_path), "png": str(png_path)}


def render_result(result: dict, path: str | Path) -> Path:
    """Plot input polygon, oracle star and model star with the safety verdict."""
    from .geometry.halfspace import Halfspaces

    poly = np.asarray(result["polygon"]["vertices"], dtype=np.float64)
    pred = np.asarray(result["model"]["vertices"], dtype=np.float64)
    oracle = result.get("oracle_vertices")
    safety = result["safety"]
    shape = result.get("shape_vs_oracle") or {}
    hs = Halfspaces.from_vertices(poly)
    violating = np.atleast_2d(hs.signed_margins(pred)).min(axis=1) < 0.0
    label = (
        f"max violation {safety['max_violation_px']:.3g} px\n"
        f"min margin {safety['min_boundary_margin_px']:.2f} px\n"
        f"rmse vs oracle {shape.get('rmse_px', float('nan')):.2f} px"
    )
    cases = [{
        "polygon": poly,
        "gt": np.asarray(oracle) if oracle is not None else None,
        "pred": pred,
        "violating": violating,
        "label": label,
    }]
    return figure_prediction_grid(
        cases,
        path,
        title=(
            f"{METHOD_LABELS.get(result['model']['method'], result['model']['method'])} — "
            f"m={result['polygon']['edge_count']} theta={result['controls']['theta_deg']:.0f}° "
            f"alpha={result['controls']['alpha']:.2f} seed={result['model']['seed']}"
        ),
        cols=1,
    )


def find_default_checkpoint(runs_dir: str | Path) -> Path:
    """Pick the best gauge run (lowest best_val_loss) as the default checkpoint."""
    import json

    runs_dir = Path(runs_dir)
    best: tuple[float, Path] | None = None
    for ckpt in sorted(runs_dir.glob("gauge_s*/best.pt")):
        summary_path = ckpt.parent / "summary.json"
        if summary_path.exists():
            val = float(json.loads(summary_path.read_text(encoding="utf-8"))["best_val_loss"])
            if best is None or val < best[0]:
                best = (val, ckpt)
    if best is None:
        raise FileNotFoundError(f"no gauge run found under {runs_dir}")
    return best[1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Generate a pentagram inside a user polygon")
    ap.add_argument("--polygon-json", required=True)
    ap.add_argument("--checkpoint", default="auto")
    ap.add_argument("--runs", default=None, help="runs dir used when --checkpoint auto")
    ap.add_argument("--theta-deg", type=float, default=90.0)
    ap.add_argument("--alpha", type=float, default=0.80)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--output", default="outputs/gauge_polygon_star/user_polygon_demo")
    args = ap.parse_args(argv)

    vertices, canvas_size = load_polygon_json(args.polygon_json)
    try:
        poly = build_polygon(vertices, canvas_size)
    except PolygonValidationError as exc:
        print(f"REJECTED [{exc.reason}] {exc.message}")
        return 2

    ckpt = args.checkpoint
    if ckpt == "auto":
        from .utils import OUTPUT_DIR

        runs = Path(args.runs) if args.runs else OUTPUT_DIR / "runs"
        ckpt = str(find_default_checkpoint(runs))
    bundle = load_bundle(ckpt, device=args.device)
    result = run_inference(
        bundle, poly, float(np.deg2rad(args.theta_deg)), args.alpha,
        seed=args.seed, canvas_size=canvas_size, steps=args.steps,
    )
    paths = save_result(result, args.output)
    safety = result["safety"]
    shape = result["shape_vs_oracle"] or {}
    print(f"checkpoint      : {ckpt}")
    print(f"polygon         : m={poly.m} area={poly.area():.1f}px^2 r_in={poly.meta['inradius']:.2f}px")
    print(f"model vertices  :\n{np.asarray(result['model']['vertices']).round(2)}")
    if result["oracle_vertices"] is not None:
        print(f"oracle vertices :\n{np.round(result['oracle_vertices'], 2)}")
        print(f"shape vs oracle : rmse={shape['rmse_px']:.3f}px chamfer={shape['chamfer_px']:.3f}px "
              f"hausdorff={shape['hausdorff_px']:.3f}px ratio_err={shape['ratio_error']:.4f} "
              f"simple={bool(shape['is_simple'])}")
    print(f"safety          : max_violation={safety['max_violation_px']:.3g}px "
          f"violating_vertices={safety['n_violating_vertices']} "
          f"min_margin={safety['min_boundary_margin_px']:.3f}px")
    print(f"wrote           : {paths['json']}")
    print(f"                  {paths['png']}")
    return 0 if safety["n_violating_vertices"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
