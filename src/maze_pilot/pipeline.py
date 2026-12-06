"""Pilot orchestration: endpoints -> paths -> ellipses -> regions -> QP -> validation."""

from __future__ import annotations

import json
import math
import shutil
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import PilotConfig
from .coords import (
    arc_length_resample,
    cells_to_xy,
    image_halfspaces_to_physical,
    image_to_physical_xy,
)
from .endpoints import EndpointPair, sample_pairs
from .maps import MazeMap, select_maps
from .optimize import OptimizationResult, optimize_trajectory
from .pse_adapter import AdapterError, EllipseChain, PSEAdapter
from .regions import (
    RegionSet,
    build_regions,
    continuity_report,
    intersection_radius,
    verify_regions,
)
from .search import PathResult, find_paths, path_length_m
from .validate import halfspace_violations, segment_collisions, validate_sample
from .visualize import render_contact_sheet, render_sample

REPAIR_FACTORS = (0.9, 0.75, 0.6, 0.45, 0.3, 0.15)
# The GT is arc-length resampled to N points (plan sec 10); each resampling can cut a
# corner, so the QP is re-run with the resampled polyline as the new reference.
RESAMPLE_ROUNDS = 24
# Below this point movement the arc-length resampling is effectively the identity.
RESAMPLE_SETTLED_M = 0.005


@dataclass
class SampleRecord:
    sample_id: str
    map_id: str
    num_vertices: int
    grid_size: int
    resolution_m: float
    pair_id: str
    variant: int
    stratum: str
    raw_length_m: float
    optimized_length_m: float
    n_ellipses: int
    ellipse_clear_fraction: float
    region_ok: bool
    continuity_failures: int
    repairs: int
    opt_status: str
    opt_solver: str
    opt_time_s: float
    max_violation_m: float
    validation_ok: bool
    failed_checks: str
    status: str
    reason: str
    output_dir: str

    def to_row(self) -> Dict[str, object]:
        return asdict(self)


class PilotError(RuntimeError):
    """Raised when the pilot cannot run at all (configuration/asset problems)."""


class PilotPipeline:
    def __init__(self, cfg: PilotConfig, adapter: Optional[PSEAdapter] = None) -> None:
        self.cfg = cfg
        self.adapter = adapter or PSEAdapter(
            resolution_m=cfg.geometry.resolution_m,
            checkpoint=cfg.checkpoint,
            device=cfg.device,
        )
        self.records: List[SampleRecord] = []
        self.sample_images: List[Path] = []
        self.pair_records: List[Dict[str, object]] = []

    # -- main loop -------------------------------------------------------
    def run(self) -> Dict[str, object]:
        cfg = self.cfg
        out = cfg.output_dir
        (out / "samples").mkdir(parents=True, exist_ok=True)
        (out / "rejected").mkdir(parents=True, exist_ok=True)
        self._write_environment(out)

        maps = select_maps(cfg.dataset_root, cfg.map_specs, cfg.geometry.resolution_m, cfg.selection_seed)
        self._write_selected_maps(out, maps)
        t_start = time.perf_counter()

        for maze in maps:
            try:
                pairs = sample_pairs(maze, cfg, cfg.pairs_per_map)
            except Exception as exc:
                self._reject(f"{maze.instance}__endpoints", "endpoints", f"{type(exc).__name__}: {exc}", {})
                continue
            for pair in pairs:
                self.pair_records.append({"map_id": maze.instance, **pair.to_dict()})
                try:
                    paths = find_paths(
                        maze.blocked, pair.start_cell, pair.goal_cell, cfg.search,
                        maze.resolution_m, cfg.search.max_paths_per_pair,
                    )
                except Exception as exc:
                    self._reject(
                        f"{maze.instance}__{pair.pair_id}", "path_search",
                        f"{type(exc).__name__}: {exc}", {"pair": pair.to_dict()},
                    )
                    continue
                for path in paths:
                    self._process(maze, pair, path)

        self._write_pairs(out)
        summary = self._write_outputs(out, elapsed=time.perf_counter() - t_start)
        return summary

    # -- one sample ------------------------------------------------------
    def _process(self, maze: MazeMap, pair: EndpointPair, path: PathResult) -> None:
        cfg = self.cfg
        n = cfg.geometry.num_points
        sample_id = f"{maze.instance}__{pair.pair_id}__v{path.variant}"
        raw_cells_xy = cells_to_xy(path.cells, maze.resolution_m)
        raw_xy = arc_length_resample(raw_cells_xy, n)
        stage = "ellipse_inference"
        try:
            chain = self.adapter.infer(maze.grid, raw_xy)
            ellipse_clear = np.array(
                [self.adapter.exact_clearance(chain, i, maze.blocked) for i in range(len(chain))],
                dtype=bool,
            )
            regions = self._build_regions(chain, maze)
            region_report = verify_regions(chain, regions, maze.blocked, maze.resolution_m)
            bounds = maze.extent
            continuity = continuity_report(regions, cfg.geometry.min_intersection_radius_m, bounds)

            repairs = 0
            repair_indices: List[int] = []
            stage = "region_verification"
            if not region_report["ok"] and repairs < cfg.geometry.max_repair_attempts:
                chain, regions, region_report, ellipse_clear, continuity, repair_indices = self._repair(
                    maze, raw_xy, chain, regions, region_report, continuity, ellipse_clear, repair_indices
                )
                repairs += 1
            if not region_report["ok"]:
                self._reject(
                    sample_id, "region_verification",
                    "invalid_region",
                    {"region_report": region_report, "ellipse_clear_fraction": float(ellipse_clear.mean())},
                )
                return

            stage = "continuity"
            while not continuity["ok"] and repairs < cfg.geometry.max_repair_attempts:
                before = len(repair_indices)
                chain, regions, region_report, ellipse_clear, continuity, repair_indices = self._repair(
                    maze, raw_xy, chain, regions, region_report, continuity, ellipse_clear, repair_indices
                )
                repairs += 1
                if len(repair_indices) == before and not continuity["ok"]:
                    break
            if not continuity["ok"]:
                self._reject(
                    sample_id, "continuity", "continuity_not_restored",
                    {"continuity": continuity, "repairs": repairs},
                )
                return
            stage = "optimization"
            opt = optimize_trajectory(
                regions, raw_xy, pair.start_xy, pair.goal_xy, cfg.optimization
            )
            if not opt.success:
                self._reject(
                    sample_id, "optimization", f"qp_{opt.status}",
                    {"optimization": opt.to_dict(), "continuity": continuity},
                )
                return

            stage = "resample"
            gt, opt = self._finalise_trajectory(regions, opt, pair, maze, n)
            if gt is None:
                self._reject(
                    sample_id, "resample", "resample_not_converged",
                    {"optimization": opt.to_dict()},
                )
                return

            stage = "validation"
            # The exported training target is the QP station output, so validate that
            # exact array: exact raster collision on every segment and containment in
            # every station half-space.  Validating the arc-resampled ``gt`` instead
            # (the old behaviour) proved nothing about the file on disk.
            validation = validate_sample(
                trajectory=opt.trajectory,
                regions=regions,
                region_report=region_report,
                continuity=continuity,
                blocked=maze.blocked,
                resolution=maze.resolution_m,
                start_xy=pair.start_xy,
                goal_xy=pair.goal_xy,
                endpoint_delta_m=cfg.optimization.endpoint_delta_m,
                num_points=n,
                ellipse_clear=ellipse_clear,
                repair_attempts=repairs,
                resample_check=False,
            )
            if not validation.ok:
                self._reject(
                    sample_id, "validation", "final_checks_failed",
                    {"validation": validation.to_dict()},
                )
                return

            self._save_sample(
                sample_id, maze, pair, path, raw_xy, chain, regions, region_report,
                continuity, opt, validation, repairs, repair_indices, ellipse_clear,
            )
        except AdapterError:
            raise
        except Exception as exc:  # any unforeseen failure is a rejected sample, logged in full
            self._reject(
                sample_id, stage, f"{type(exc).__name__}: {exc}",
                {"traceback": traceback.format_exc()},
            )

    def _finalise_trajectory(self, regions, opt, pair, maze, n):
        """Arc-length resample the QP result, re-optimising until the GT passes.

        ``arc_length_resample`` of a polyline places points on that polyline, but the
        chords between them can cut a corner, so the resampled polyline is checked
        exactly and, when it fails, used as the next QP reference.
        """

        trajectory = arc_length_resample(opt.trajectory, n)
        previous = None
        for _ in range(RESAMPLE_ROUNDS):
            if self._gt_is_valid(trajectory, regions, maze):
                return trajectory, opt
            if previous is not None and np.max(np.abs(trajectory - previous)) < RESAMPLE_SETTLED_M:
                return trajectory, opt
            previous = trajectory
            nxt = optimize_trajectory(
                regions, trajectory, pair.start_xy, pair.goal_xy, self.cfg.optimization
            )
            if not nxt.success:
                return None, nxt
            opt = nxt
            trajectory = arc_length_resample(opt.trajectory, n)
        if self._gt_is_valid(trajectory, regions, maze):
            return trajectory, opt
        return None, opt

    @staticmethod
    def _gt_is_valid(trajectory, regions, maze) -> bool:
        if not np.all(np.isfinite(trajectory)):
            return False
        _first, n_bad = segment_collisions(maze.blocked, trajectory, maze.resolution_m)
        return n_bad == 0

    def _build_regions(self, chain: EllipseChain, maze: MazeMap) -> RegionSet:
        cfg = self.cfg
        return build_regions(
            chain,
            maze.blocked,
            maze.resolution_m,
            region_margin_m=cfg.geometry.region_margin_m,
            max_planes=cfg.geometry.max_planes,
            window_margin_m=cfg.geometry.window_margin_m,
            refine=cfg.geometry.refine,
        )

    def _repair(self, maze, raw_xy, chain, regions, region_report, continuity, ellipse_clear, repair_indices):
        """Pull the two centres of the worst failing pair together, then re-verify."""

        cfg = self.cfg
        if not continuity["failed"]:
            return chain, regions, region_report, ellipse_clear, continuity, repair_indices
        pair = continuity["failed"][0]["pair"]
        i, j = int(pair[0]), int(pair[1])
        c = chain.centres.copy()
        mid = 0.5 * (c[i] + c[j])
        for factor in REPAIR_FACTORS:
            centres = c.copy()
            centres[i] = mid + (c[i] - mid) * factor
            centres[j] = mid + (c[j] - mid) * factor
            cand = EllipseChain(
                centres=centres, a=chain.a.copy(), b=chain.b.copy(), theta=chain.theta.copy(),
                start_xy=chain.start_xy, goal_xy=chain.goal_xy,
            )
            clear = np.array(
                [self.adapter.exact_clearance(cand, k, maze.blocked) for k in (i, j)], dtype=bool
            )
            if not clear.all():
                continue
            cand_regions = self._build_regions(cand, maze)
            cand_region_report = verify_regions(cand, cand_regions, maze.blocked, maze.resolution_m)
            if not cand_region_report["ok"]:
                continue
            cand_continuity = continuity_report(
                cand_regions, cfg.geometry.min_intersection_radius_m, maze.extent
            )
            if cand_continuity["ok"]:
                ellipse_clear = ellipse_clear.copy()
                ellipse_clear[i] = ellipse_clear[j] = True
                return (
                    cand, cand_regions, cand_region_report, ellipse_clear, cand_continuity,
                    repair_indices + [i, j],
                )
        return chain, regions, region_report, ellipse_clear, continuity, repair_indices

    # -- outputs ---------------------------------------------------------
    def _save_sample(self, sample_id, maze, pair, path, raw_xy, chain, regions, region_report,
                     continuity, opt, validation, repairs, repair_indices, ellipse_clear=None) -> None:
        out = self.cfg.output_dir / "samples" / sample_id
        out.mkdir(parents=True, exist_ok=True)
        res = maze.resolution_m
        height = maze.height
        raw_len = float(path.length_m)
        opt_len = float(np.linalg.norm(np.diff(opt.trajectory, axis=0), axis=1).sum())

        # Internal computation stays in the image frame (adapter, exact cell traversal,
        # QP all use it).  Everything written for the network is converted once here,
        # including the half-space normals and offsets; flipping only the trajectory
        # would leave the map tokens and corridors in the other frame.
        raw_physical = image_to_physical_xy(raw_xy, res, height).astype(np.float32)
        trajectory_physical = image_to_physical_xy(opt.trajectory, res, height).astype(np.float32)
        centres_physical = image_to_physical_xy(chain.centres, res, height).astype(np.float32)
        start_goal_image = np.stack([pair.start_xy, pair.goal_xy])
        start_goal_physical = image_to_physical_xy(start_goal_image, res, height).astype(np.float32)
        A_physical, b_physical = image_halfspaces_to_physical(regions.A, regions.b, res, height)
        theta_physical = (-chain.theta).astype(np.float32)
        ellipse_clear = np.ones(len(chain), dtype=bool) if ellipse_clear is None else ellipse_clear
        clear_fraction = float(np.mean(ellipse_clear)) if len(ellipse_clear) else float("nan")
        frame = "physical_y_up_pixel_centre"
        np.savez_compressed(
            out / "sample.npz",
            raw_path_xy=raw_physical,
            resampled_path_xy=raw_physical,
            trajectory_xy=trajectory_physical,
            ellipse_centres=centres_physical,
            ellipse_a=chain.a.astype(np.float32),
            ellipse_b=chain.b.astype(np.float32),
            ellipse_theta=theta_physical,
            region_A=A_physical.astype(np.float32),
            region_b=b_physical.astype(np.float32),
            region_n_planes=regions.n_planes.astype(np.int16),
            start_xy=start_goal_physical[0],
            goal_xy=start_goal_physical[1],
            occupancy=maze.grid.astype(np.uint8),
            coordinate_frame=np.array(frame),
        )
        for name in ("raw_path", "resampled_path", "ellipses", "polytopes", "optimized_trajectory"):
            np.savez_compressed(
                out / f"{name}.npz",
                **{
                    "raw_path": {"raw_path_xy": raw_physical},
                    "resampled_path": {"resampled_path_xy": raw_physical},
                    "ellipses": {"ellipse_centres": centres_physical, "ellipse_a": chain.a,
                                 "ellipse_b": chain.b, "ellipse_theta": theta_physical},
                    "polytopes": {"region_A": A_physical, "region_b": b_physical,
                                  "region_n_planes": regions.n_planes},
                    "optimized_trajectory": {"trajectory_xy": trajectory_physical},
                }[name],
                coordinate_frame=np.array(frame),
            )
        metadata = {
            "sample_id": sample_id,
            "coordinate_frame": frame,
            "trajectory_source": "qp_optimised_stations",
            "map": maze.to_dict(),
            "pair": pair.to_dict(),
            "path": {
                "variant": int(path.variant),
                "cells": int(path.num_cells),
                "raw_length_m": raw_len,
                "optimized_length_m": opt_len,
                "length_change_m": opt_len - raw_len,
                "tie_break_seed": int(path.tie_break_seed),
            },
            "ellipses": {
                "count": len(chain),
                "a_median_m": float(np.median(chain.a)),
                "b_median_m": float(np.median(chain.b)),
                "all_obstacle_free": bool(np.all(ellipse_clear)),
                "clear_fraction": clear_fraction,
            },
            "regions": {
                "count": len(regions),
                "verified": bool(region_report["ok"]),
                "n_invalid": region_report["n_invalid"],
                "violating_regions": region_report.get("violating_regions", []),
                "area_median_m2": float(np.median(regions.area)),
            },
            "continuity": {
                "ok": bool(continuity["ok"]),
                "n_failed": continuity["n_failed"],
                "min_radius_m": continuity["min_radius_m"],
                "median_radius_m": continuity["median_radius_m"],
            },
            "repairs": {"attempts": repairs, "stations": sorted(set(int(v) for v in repair_indices))},
            "optimization": opt.to_dict(),
            "adapter": self.adapter.describe(),
        }
        (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        (out / "validation.json").write_text(json.dumps(validation.to_dict(), indent=2), encoding="utf-8")
        title = [
            f"{maze.instance} ({maze.source_size}px, {maze.num_vertices} vertices) | pair {pair.pair_id} v{path.variant} | {pair.stratum}",
            f"raw {raw_len:.1f} m -> opt {opt_len:.1f} m | ellipses {len(chain)} "
            f"| regions ok {region_report['ok']} | continuity fails {continuity['n_failed']} | repairs {repairs}",
            f"QP {opt.status} ({opt.solver}) | max violation {opt.max_violation_m:.2e} m | validation {'PASS' if validation.ok else 'FAIL'}",
        ]
        render_sample(
            out / "visualization.png", maze.blocked, maze.resolution_m, raw_xy,
            opt.trajectory, chain, regions, pair.start_xy, pair.goal_xy, title,
            repair_points=repair_indices,
        )
        self.sample_images.append(out / "visualization.png")
        self.records.append(
            SampleRecord(
                sample_id=sample_id, map_id=maze.instance, num_vertices=maze.num_vertices,
                grid_size=maze.source_size, resolution_m=maze.resolution_m,
                pair_id=pair.pair_id, variant=int(path.variant), stratum=pair.stratum,
                raw_length_m=raw_len, optimized_length_m=opt_len, n_ellipses=len(chain),
                ellipse_clear_fraction=clear_fraction, region_ok=bool(region_report["ok"]),
                continuity_failures=int(continuity["n_failed"]), repairs=int(repairs),
                opt_status=str(opt.status), opt_solver=str(opt.solver), opt_time_s=float(opt.time_s),
                max_violation_m=float(opt.max_violation_m), validation_ok=True,
                failed_checks="", status="accepted", reason="", output_dir=str(out),
            )
        )

    def _reject(self, sample_id: str, stage: str, reason: str, details: Dict[str, object]) -> None:
        out = self.cfg.output_dir / "rejected" / sample_id
        out.mkdir(parents=True, exist_ok=True)
        payload = {"sample_id": sample_id, "stage": stage, "reason": reason, "details": details,
                   "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
        (out / "failure.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        self.records.append(
            SampleRecord(
                sample_id=sample_id, map_id=sample_id.split("__")[0], num_vertices=0, grid_size=0,
                resolution_m=float(self.cfg.geometry.resolution_m), pair_id="", variant=-1,
                stratum="", raw_length_m=float("nan"), optimized_length_m=float("nan"),
                n_ellipses=0, ellipse_clear_fraction=float("nan"), region_ok=False,
                continuity_failures=-1, repairs=-1, opt_status="", opt_solver="", opt_time_s=float("nan"),
                max_violation_m=float("nan"), validation_ok=False, failed_checks="",
                status="rejected", reason=f"{stage}:{reason}", output_dir=str(out),
            )
        )

    def _write_environment(self, out: Path) -> None:
        import platform

        import cvxpy
        import ellipsenet
        import scipy

        info = self.adapter.describe()
        text = [
            "# Pilot environment",
            "",
            f"- python: {platform.python_version()} ({platform.system()} {platform.release()})",
            f"- ellipsenet: {ellipsenet.__version__}",
            f"- checkpoint: `{info['checkpoint_path']}`",
            f"- checkpoint sha256: `{info['checkpoint_sha256']}`",
            f"- parameters: {info['num_parameters']:,}",
            f"- cvxpy: {cvxpy.__version__}; scipy: {scipy.__version__}",
            f"- resolution_m: {self.cfg.geometry.resolution_m}",
            f"- device: {info['device']}",
            "",
            "Metric scale is a pilot decision, not a checkpoint property: the shipped",
            "training data mixes 0.25 m and 0.3125 m crops and records the scale per scene.",
            f"Here {self.cfg.geometry.resolution_m} m/cell keeps corridor widths inside the",
            "trained geometry range while leaving room for the 0.5 m minor-axis floor.",
        ]
        (out / "environment_report.md").write_text("\n".join(text) + "\n", encoding="utf-8")

    def _write_selected_maps(self, out: Path, maps: Sequence[MazeMap]) -> None:
        rows = ["map_id,grid_size,num_vertices,free_fraction,start_cell_xy,goal_cell_xy,start_xy_m,goal_xy_m"]
        for m in maps:
            d = m.to_dict()
            rows.append(
                f"{d['instance']},{d['grid_size']},{d['num_vertices']},{d['free_fraction']:.4f},"
                f"\"{d['start_cell_xy']}\",\"{d['goal_cell_xy']}\","
                f"{d['start_xy_m'][0]:.2f} {d['start_xy_m'][1]:.2f},{d['goal_xy_m'][0]:.2f} {d['goal_xy_m'][1]:.2f}"
            )
        (out / "selected_maps.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    def _write_pairs(self, out: Path) -> None:
        import csv

        fields = ["map_id", "pair_id", "start_cell_xy", "goal_cell_xy", "stratum",
                  "detour_ratio", "straight_distance_m", "shortest_length_m",
                  "start_xy_m", "goal_xy_m"]
        with open(out / "endpoint_pairs.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for record in self.pair_records:
                row = dict(record)
                for key in ("start_cell_xy", "goal_cell_xy", "start_xy_m", "goal_xy_m"):
                    row[key] = " ".join(str(v) for v in row.get(key, []))
                writer.writerow({key: row.get(key, "") for key in fields})

    def _write_outputs(self, out: Path, elapsed: float) -> Dict[str, object]:
        import csv

        fields = list(SampleRecord.__dataclass_fields__.keys())
        with open(out / "pilot_metrics.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for record in self.records:
                writer.writerow(record.to_row())
        if self.sample_images:
            render_contact_sheet(out / "pilot_contact_sheet.png", self.sample_images)
        return {
            "n_records": len(self.records),
            "n_accepted": sum(1 for r in self.records if r.status == "accepted"),
            "n_rejected": sum(1 for r in self.records if r.status == "rejected"),
            "elapsed_s": elapsed,
            "records": [r.to_row() for r in self.records],
        }
