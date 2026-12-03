"""Interactive canvas demo (spec section 7) — Tkinter, no extra dependencies.

Run:
    python -m experiments.gauge_polygon_star.demo.app [--checkpoint auto]

* 128x128 canvas (displayed at 4x with the y axis pointing up)
* left click adds a polygon vertex, double click / right click / "Close" closes it
* theta and alpha are user inputs, "Generate" runs the trained Gauge Diffusion
  checkpoint, "Oracle" draws the analytic pentagram (clearly labelled — the two
  are never mixed up)
* the half-space safety check is printed for the model output
* input + output are saved as JSON and PNG

A non-convex polygon is rejected with the explicit message
"当前版本只支持凸多边形"; the convex hull is never substituted.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
from pathlib import Path

import numpy as np

from ..diffusion.methods import METHOD_LABELS
from ..diffusion.sample import Bundle, load_bundle
from ..geometry.gauge import Gauge
from ..geometry.polygon import CANVAS_SIZE, PolygonValidationError
from ..geometry.star_generator import StarGenerationError, generate_star
from ..infer import (
    NON_CONVEX_MESSAGE,
    build_polygon,
    find_default_checkpoint,
    run_inference,
    save_result,
)
from ..utils import OUTPUT_DIR, dump_json

SCALE = 4  # display scale: 128 px canvas -> 512 px window


class CanvasDemo:
    def __init__(self, root, bundle: Bundle, canvas_size: float = CANVAS_SIZE,
                 steps: int = 50, outdir: Path | None = None) -> None:
        import tkinter as tk
        from tkinter import scrolledtext

        self.tk = tk
        self.root = root
        self.bundle = bundle
        self.canvas_size = float(canvas_size)
        self.steps = int(steps)
        self.outdir = Path(outdir) if outdir else OUTPUT_DIR / "demo"
        self.vertices: list[list[float]] = []
        self.poly = None
        self.model_result: dict | None = None
        self.oracle_star: np.ndarray | None = None
        self.nonconvex_message: str | None = None

        root.title("Gauge Diffusion — 凸多边形内五角星 (convex polygon pentagram)")
        self.side = int(canvas_size * SCALE)
        self.cv = tk.Canvas(root, width=self.side, height=self.side, bg="white",
                            highlightthickness=1, highlightbackground="#888888")
        self.cv.grid(row=0, column=0, rowspan=2, padx=6, pady=6)
        self.cv.bind("<Button-1>", self.on_click)
        self.cv.bind("<Button-3>", lambda e: self.close_polygon())
        self.cv.bind("<Double-Button-1>", lambda e: self.close_polygon())

        panel = tk.Frame(root)
        panel.grid(row=0, column=1, sticky="nw", padx=6, pady=6)

        tk.Label(panel, text="θ angle (deg)").pack(anchor="w")
        self.theta_var = tk.StringVar(value="90")
        tk.Entry(panel, textvariable=self.theta_var, width=10).pack(anchor="w")
        tk.Label(panel, text="α size coefficient").pack(anchor="w")
        self.alpha_var = tk.StringVar(value="0.80")
        tk.Entry(panel, textvariable=self.alpha_var, width=10).pack(anchor="w")
        tk.Label(panel, text="DDIM steps").pack(anchor="w")
        self.steps_var = tk.StringVar(value=str(self.steps))
        tk.Entry(panel, textvariable=self.steps_var, width=10).pack(anchor="w")

        self.status_var = tk.StringVar(value="Left click: add vertex · Double/right click: close")
        tk.Label(panel, textvariable=self.status_var, wraplength=380, justify="left",
                 fg="#b03030").pack(anchor="w", pady=(6, 4))

        for text, cmd in [
            ("Close polygon (闭合)", self.close_polygon),
            ("Clear (清空重画)", self.clear),
            ("Generate — model (模型生成)", self.generate),
            ("Oracle — analytic (解析参照)", self.draw_oracle),
            ("Save JSON + PNG", self.save),
        ]:
            tk.Button(panel, text=text, command=cmd, width=32).pack(anchor="w", pady=1)

        tk.Label(panel, text=f"checkpoint: {Path(bundle.path).name}", fg="#406040",
                 wraplength=380, justify="left").pack(anchor="w", pady=(8, 0))
        tk.Label(panel, text=f"method: {METHOD_LABELS.get(bundle.method, bundle.method)}",
                 fg="#406040").pack(anchor="w")

        self.log = scrolledtext.ScrolledText(root, height=14, width=110, font=("Consolas", 9))
        self.log.grid(row=1, column=1, sticky="nsew", padx=6, pady=(0, 6))
        self.log.configure(state="disabled")
        root.bind("<Escape>", lambda e: self.clear())
        root.bind("<Return>", lambda e: self.close_polygon())
        self.redraw()

    # ------------------------------------------------------------------ util
    def _to_screen(self, pt) -> tuple[float, float]:
        x, y = float(pt[0]), float(pt[1])
        return x * SCALE, self.side - y * SCALE

    def _to_canvas(self, px: float, py: float) -> tuple[float, float]:
        return px / SCALE, (self.side - py) / SCALE

    def write(self, message: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", message.rstrip() + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def status(self, message: str) -> None:
        self.status_var.set(message)

    # -------------------------------------------------------------- drawing
    def redraw(self) -> None:
        cv = self.cv
        cv.delete("all")
        for g in range(0, int(self.canvas_size) + 1, 16):
            a = self._to_screen((g, 0))
            b = self._to_screen((g, self.canvas_size))
            c = self._to_screen((0, g))
            d = self._to_screen((self.canvas_size, g))
            cv.create_line(*a, *b, fill="#ececec")
            cv.create_line(*c, *d, fill="#ececec")

        if self.poly is not None:
            pts = [c for v in self.poly.vertices for c in self._to_screen(v)]
            cv.create_polygon(*pts, fill="#dce9f5", outline="#1f4e79", width=2)
            hs = self.poly.to_halfspaces()
            cx, cy = self._to_screen(hs.center)
            r = hs.inradius * SCALE
            cv.create_oval(cx - r, cy - r, cx + r, cy + r, outline="#2ca02c", dash=(4, 4))
            cv.create_oval(cx - 2, cy - 2, cx + 2, cy + 2, fill="#2ca02c", outline="")
        elif len(self.vertices) > 1:
            pts = [c for v in self.vertices for c in self._to_screen(v)]
            cv.create_line(*pts, fill="#1f4e79", width=2)

        for i, v in enumerate(self.vertices):
            x, y = self._to_screen(v)
            cv.create_oval(x - 3, y - 3, x + 3, y + 3, fill="#1f4e79", outline="")
            cv.create_text(x + 8, y - 8, text=str(i), fill="#1f4e79", font=("Consolas", 7))

        if self.oracle_star is not None:
            pts = [c for v in self.oracle_star for c in self._to_screen(v)]
            cv.create_polygon(*pts, fill="", outline="#2ca02c", width=2, dash=(5, 3))
            cv.create_text(self._to_screen(self.oracle_star[0])[0] + 12,
                           self._to_screen(self.oracle_star[0])[1],
                           text="oracle", fill="#2ca02c", font=("Consolas", 8))

        if self.model_result is not None:
            star = np.asarray(self.model_result["model"]["vertices"], dtype=float)
            pts = [c for v in star for c in self._to_screen(v)]
            cv.create_polygon(*pts, fill="#f3c7c3", outline="#d62728", width=2)
            for k, v in enumerate(star):
                x, y = self._to_screen(v)
                cv.create_oval(x - 2, y - 2, x + 2, y + 2,
                               fill="#d62728" if k % 2 == 0 else "#ff7f0e", outline="")
            cv.create_text(self._to_screen(star[0])[0] + 12, self._to_screen(star[0])[1] - 10,
                           text="model", fill="#d62728", font=("Consolas", 8))

    # --------------------------------------------------------------- actions
    def on_click(self, event) -> None:
        if self.poly is not None:
            self.status("Polygon already closed — press Clear to draw a new one.")
            return
        self.vertices.append(list(self._to_canvas(event.x, event.y)))
        self.oracle_star = None
        self.model_result = None
        self.status(f"{len(self.vertices)} vertices")
        self.redraw()

    def clear(self) -> None:
        self.vertices = []
        self.poly = None
        self.oracle_star = None
        self.model_result = None
        self.nonconvex_message = None
        self.status("Cleared. Left click: add vertex · Double/right click: close")
        self.redraw()

    def close_polygon(self) -> bool:
        if len(self.vertices) < 3:
            self.status("Need at least 3 vertices")
            return False
        try:
            self.poly = build_polygon(self.vertices, self.canvas_size)
        except PolygonValidationError as exc:
            self.poly = None
            if exc.reason == "non_convex":
                self.nonconvex_message = NON_CONVEX_MESSAGE
                self.status(NON_CONVEX_MESSAGE)
            else:
                self.status(f"Rejected [{exc.reason}]: {exc.message}")
            self.write(f"REJECTED [{exc.reason}] {exc.message}")
            self.redraw()
            return False
        hs = self.poly.to_halfspaces()
        self.status(f"Convex polygon: m={self.poly.m}, area={self.poly.area():.1f}px², "
                    f"r_in={hs.inradius:.2f}px — press Generate")
        self.write(
            f"POLYGON ok  m={self.poly.m}  area={self.poly.area():.2f}px^2  "
            f"r_in={hs.inradius:.3f}px  center=({hs.center[0]:.2f},{hs.center[1]:.2f})  "
            f"halfspaces d_min={hs.d.min():.3f}"
        )
        self.redraw()
        return True

    def _controls(self):
        theta = float(np.deg2rad(float(self.theta_var.get())))
        alpha = float(self.alpha_var.get())
        steps = int(self.steps_var.get())
        if not (0.0 <= alpha < 1.0):
            raise ValueError("alpha must be in [0, 1)")
        return theta, alpha, steps

    def draw_oracle(self) -> None:
        if self.poly is None and not self.close_polygon():
            return
        try:
            theta, alpha, _ = self._controls()
        except ValueError as exc:
            self.status(f"Invalid parameters: {exc}")
            return
        try:
            star = generate_star(Gauge(self.poly.to_halfspaces()), theta, alpha, min_radius=0.0)
        except StarGenerationError as exc:
            self.status(f"Oracle failed: {exc.message}")
            return
        self.oracle_star = star.vertices
        self.write(f"ORACLE (analytic, NOT the model)  theta={np.rad2deg(theta):.1f}deg "
                   f"alpha={alpha:.2f}  R={star.outer_radius:.2f}px")
        self.status("Oracle star drawn (green dashed) — this is not the model output")
        self.redraw()

    def generate(self) -> None:
        if self.poly is None and not self.close_polygon():
            return
        try:
            theta, alpha, steps = self._controls()
        except ValueError as exc:
            self.status(f"Invalid parameters: {exc}")
            return
        self.status("Running the model ...")
        self.root.update_idletasks()
        result = run_inference(self.bundle, self.poly, theta, alpha,
                               seed=0, canvas_size=self.canvas_size, steps=steps)
        self.model_result = result
        self.oracle_star = (np.asarray(result["oracle_vertices"])
                            if result.get("oracle_vertices") is not None else None)
        safety = result["safety"]
        shape = result.get("shape_vs_oracle") or {}
        self.write(
            f"MODEL  theta={np.rad2deg(theta):.1f}deg alpha={alpha:.2f} steps={steps} "
            f"({result['model']['inference_s']*1000:.1f} ms)\n"
            f"  max_violation={safety['max_violation_px']:.3e}px  "
            f"violating_vertices={safety['n_violating_vertices']}/10  "
            f"min_margin={safety['min_boundary_margin_px']:.3f}px  "
            f"min(1-g)={safety['min_gauge_complement']:.3f}\n"
            f"  vs oracle: rmse={shape.get('rmse_px', float('nan')):.3f}px "
            f"hausdorff={shape.get('hausdorff_px', float('nan')):.3f}px "
            f"ratio_err={shape.get('ratio_error', float('nan')):.4f} "
            f"simple={bool(shape.get('is_simple', 0))}"
        )
        ok = safety["n_violating_vertices"] == 0
        self.status(
            ("SAFETY PASS: all 10 vertices strictly inside P  " if ok
             else f"SAFETY FAIL: {safety['n_violating_vertices']} vertices outside P  ")
            + f"(max violation {safety['max_violation_px']:.2e} px)"
        )
        self.redraw()

    def save(self) -> None:
        if self.poly is None:
            self.status("Nothing to save — close a polygon first")
            return
        if self.model_result is None:
            self.generate()
            if self.model_result is None:
                return
        stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        outdir = self.outdir / f"demo_{stamp}"
        payload = dict(self.model_result)
        payload["demo"] = {
            "input_vertices": self.vertices,
            "source": "interactive Tkinter canvas",
            "saved_at": stamp,
        }
        paths = save_result(payload, outdir, stem="demo")
        self.write(f"SAVED  {paths['json']}\n       {paths['png']}")
        self.status(f"Saved to {outdir}")

    # ------------------------------------------------------------- self test
    def self_test(self) -> dict:
        """Drive the same code paths without a mouse (used by CI / verification)."""
        self.vertices = [[20, 24], [78, 12], [112, 42], [102, 98], [62, 116], [18, 88]]
        ok = self.close_polygon()
        self.draw_oracle()
        self.generate()
        self.save()
        report = {
            "closed_ok": ok,
            "model_ran": self.model_result is not None,
            "safety": self.model_result["safety"] if self.model_result else None,
            "shape_vs_oracle": self.model_result.get("shape_vs_oracle") if self.model_result else None,
        }
        # non-convex rejection path (must not silently take the convex hull)
        self.clear()
        self.vertices = [[20, 20], [100, 20], [100, 100], [70, 100], [70, 60], [20, 60]]
        report["nonconvex_rejected"] = not self.close_polygon()
        report["nonconvex_message"] = self.nonconvex_message
        return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Interactive convex-polygon pentagram demo")
    ap.add_argument("--checkpoint", default="auto")
    ap.add_argument("--runs", default=None)
    ap.add_argument("--theta-deg", type=float, default=90.0)
    ap.add_argument("--alpha", type=float, default=0.8)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--outdir", default=None, help="where Save writes JSON/PNG")
    ap.add_argument("--self-test", action="store_true", help="run headless smoke test and exit")
    args = ap.parse_args(argv)

    ckpt = args.checkpoint
    if ckpt == "auto":
        runs = Path(args.runs) if args.runs else OUTPUT_DIR / "runs"
        ckpt = str(find_default_checkpoint(runs))
    bundle = load_bundle(ckpt, device=args.device)
    print(f"[demo] checkpoint {ckpt} (method={bundle.method})")

    try:
        import tkinter as tk

        root = tk.Tk()
    except Exception as exc:  # pragma: no cover - no display
        print(f"[demo] no Tk display available: {exc}")
        return 3

    app = CanvasDemo(root, bundle, canvas_size=CANVAS_SIZE, steps=args.steps,
                     outdir=Path(args.outdir) if args.outdir else OUTPUT_DIR / "demo")
    if args.self_test:
        report = app.self_test()
        out = Path(args.outdir or OUTPUT_DIR / "demo") / "demo_self_test.json"
        dump_json(report, out)
        print(json.dumps(report, indent=2, default=float)[:2000])
        root.destroy()
        return 0 if (report["closed_ok"] and report["model_ran"] and report["nonconvex_rejected"]) else 1
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
