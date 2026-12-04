import json
import numpy as np
from experiments.gauge_polygon_star.delayed.config import ExperimentConfig
from experiments.gauge_polygon_star.delayed.polygon_generator import generate_polygons
from experiments.gauge_polygon_star.delayed.star_features import extract_star_features

cfg = ExperimentConfig.load("delayed_polygon_gauge")
gen_cfg = cfg.delayed.polygon_generator
rng = np.random.default_rng(0)
ang = np.linspace(0, 2 * np.pi, 10, endpoint=False) + 0.3
rad = np.where(np.arange(10) % 2 == 0, 20.0, 9.0)
v = np.stack([rad * np.cos(ang) + 64, rad * np.sin(ang) + 64], -1)[None].repeat(300, 0)
f = extract_star_features(v)
b = generate_polygons(v, f, rng, gen_cfg)
s = b.summary()
print("valid_rate", round(s["polygon_valid_rate"], 3), "target_rate", round(s["collision_target_rate"], 3))
print("collision", {k: round(x, 4) for k, x in s["collision_ratio"].items()})
print("cuts", s["num_cut_edges"], "tau", {k: round(x, 4) for k, x in s["cut_depth_tau"].items()})
print("failures", s["failure_histogram"], "pred_gauge", {k: round(x, 3) for k, x in s["pred_gauge_max"].items()})
