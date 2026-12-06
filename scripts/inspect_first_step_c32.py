"""Plot the first DDIM prediction and the latent-space trajectory for one c32 sample.

The first step starts from pure noise, so ``x_hat_0`` is the model's one-shot guess.
The latent panel shows the same prediction in ``z`` coordinates, where every point lives
in its own gauge-expanded domain (so the shape is not a room-space path).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from gauge_trajectory_diffusion.data.c32_scale import (  # noqa: E402
    load_c32,
    normalised_to_metres,
)
from gauge_trajectory_diffusion.geometry.pointwise_gauge import gauge_values, inverse  # noqa: E402

import predict_c32_with_model as P  # noqa: E402


def ddim_with_history(model, process, batch, polys, steps: int, generator, device):
    """DDIM loop that keeps every ``x_hat_0`` estimate."""
    diffusion = process.diffusion
    abar = diffusion.alphas_cumprod.to(torch.float64)
    num = int(diffusion.num_timesteps)
    seq = np.linspace(0, num - 1, steps + 1).round().astype(int)[::-1]
    shape = (batch.batch, batch.num_points, 2)
    q = torch.randn(shape, generator=generator, dtype=torch.float32).to(device)
    history = []
    for k, t_int in enumerate(seq):
        t = torch.full((batch.batch,), int(t_int), dtype=torch.long, device=device)
        u_t, x_t, lam, progress = process.denoise_input(q, t, polys)
        with torch.no_grad():
            eps = model(
                u_t=u_t, x_phys=x_t, t=t, progress=progress,
                occupancy=batch.map_occ.to(device), sdf=batch.map_sdf.to(device),
                start_goal=batch.start_goal.to(device), geom=batch.map_meta,
            )
        a_t = abar[int(t_int)]
        q0 = (q - float((1.0 - a_t).sqrt()) * eps) / float(a_t.sqrt())
        x0 = process.decode(q0, polys)
        history.append({
            "step": k,
            "t": int(t_int),
            "lambda": float(lam[0]),
            "q0": q0.detach().cpu().numpy(),
            "x0": x0.detach().cpu().numpy(),
            "eps_norm": float(eps.norm()),
        })
        if k == len(seq) - 1:
            q = q0
            break
        a_prev = abar[int(seq[k + 1])]
        q = float(a_prev.sqrt()) * q0 + float((1.0 - a_prev).sqrt()) * eps
    return q, history


def main() -> int:
    ap = argparse.ArgumentParser(description="First-step and latent-space inspection")
    ap.add_argument("--data", default="data/160m-k4p-c32q64")
    ap.add_argument("--checkpoint", default="outputs/train_128_smooth/best.pt")
    ap.add_argument("--indices", default="41")
    ap.add_argument("--resolution", type=float, default=0.4)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--regions", default="pse")
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--out", default="outputs/inspect_first_step")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, process = P.build(Path(args.checkpoint), device)
    data = load_c32(Path(args.data), "test")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    for index in [int(v) for v in args.indices.split(",") if v.strip()]:
        batch, polys, path, curve, start_goal = P.build_batch(
            data, index, device, args.resolution, args.regions)
        generator = torch.Generator(device="cpu").manual_seed(args.seed + index)
        q_final, history = ddim_with_history(model, process, batch, polys, args.steps,
                                             generator, device)
        cpu = P.cpu_polys(polys)

        first = history[0]
        x_first = first["x0"][0]
        x_final = history[-1]["x0"][0]
        z_first = process.unstandardise(torch.as_tensor(first["q0"], device=device))[0].cpu().numpy()
        z_final = process.unstandardise(torch.as_tensor(history[-1]["q0"], device=device))[0].cpu().numpy()
        try:
            z_gt = inverse(batch.trajectory_gt.to(device), polys)[0].detach().cpu().numpy()
        except Exception as exc:  # label point outside its region: no latent exists
            print(f"index {index}: label latent undefined ({exc})")
            z_gt = None

        rmse_first = float(np.sqrt(np.mean(np.sum((x_first - path) ** 2, axis=1))))
        rmse_final = float(np.sqrt(np.mean(np.sum((x_final - path) ** 2, axis=1))))
        g_first = gauge_values(torch.as_tensor(x_first, dtype=torch.float32)[None], cpu).numpy()[0]
        g_final = gauge_values(torch.as_tensor(x_final, dtype=torch.float32)[None], cpu).numpy()[0]

        occ, geom = P.build_map(data.occupancy[index], args.resolution)
        fig, axes = plt.subplots(1, 3, figsize=(19, 6.2),
                                 gridspec_kw={"width_ratios": [1.05, 1.05, 0.9]})
        ax = axes[0]
        ax.imshow(np.where(occ > 0.5, 0.0, 1.0), cmap="gray", origin="upper",
                  extent=[0, 160, 160, 0], zorder=1, interpolation="nearest")
        ax.set_aspect("equal")
        ax.set_xlim(0, 160)
        ax.set_ylim(160, 0)
        ax.plot(path[:, 0], path[:, 1], color="#2ca02c", lw=1.6, ls="--", label="PDG label")
        ax.plot(x_first[:, 0], x_first[:, 1], color="#ff7f0e", lw=2.2,
                label=f"step-1 x0 (RMSE {rmse_first:.2f} m)")
        ax.plot(x_final[:, 0], x_final[:, 1], color="#d62728", lw=1.8,
                label=f"final x0 (RMSE {rmse_final:.2f} m)")
        ax.scatter(*start_goal[0], s=70, marker="o", facecolor="white", edgecolor="black", zorder=5)
        ax.scatter(*start_goal[1], s=70, marker="*", facecolor="orange", edgecolor="black", zorder=5)
        ax.legend(loc="lower right", fontsize=7)
        ax.set_title(f"c32 test[{index}] first DDIM step (t={first['t']})", fontsize=9)

        ax = axes[1]
        stations = np.arange(len(path))
        if z_gt is not None:
            lat1 = np.linalg.norm(z_first - z_gt, axis=1)
            latf = np.linalg.norm(z_final - z_gt, axis=1)
            ax.plot(stations, lat1, color="#ff7f0e", lw=1.6, label="step-1 |z - z*|")
            ax.plot(stations, latf, color="#d62728", lw=1.2, label="final |z - z*|")
        ax.plot(stations, np.linalg.norm(x_first - path, axis=1), color="#ff7f0e", lw=1.6,
                ls="--", label="step-1 |x - x*|")
        ax.plot(stations, np.linalg.norm(x_final - path, axis=1), color="#d62728", lw=1.2,
                ls="--", label="final |x - x*|")
        ax.set_xlabel("station")
        ax.set_ylabel("distance to label (m)")
        ax.set_ylim(bottom=0)
        ax.set_xlim(0, len(path) - 1)
        ax.legend(fontsize=7)
        if z_gt is not None:
            ratio = float(np.median(np.linalg.norm(z_final - z_gt, axis=1)
                                    / np.maximum(np.linalg.norm(x_final - path, axis=1), 1e-6)))
            ax.set_title(f"latent error vs decoded error (median ratio {ratio:.1f}x)", fontsize=8)
        else:
            ax.set_title("label has no latent (points outside their regions)", fontsize=8)

        ax = axes[2]
        ax.plot(g_first, color="#ff7f0e", lw=1.8, label="step-1 gauge")
        ax.plot(g_final, color="#d62728", lw=1.4, label="final gauge")
        ax.axhline(1.0, color="black", ls=":", lw=1.0)
        ax.set_ylim(min(0.3, float(g_first.min()) - 0.05), 1.05)
        ax.set_xlabel("station")
        ax.set_ylabel("gauge")
        ax.legend(fontsize=7)
        ax.set_title(f"gauge: step-1 max {g_first.max():.2f}, final max {g_final.max():.2f}",
                     fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"sample_{index}.png", dpi=110)
        plt.close(fig)

        rows.append({
            "index": index,
            "first_t": first["t"],
            "first_lambda": first["lambda"],
            "rmse_step1": rmse_first,
            "rmse_final": rmse_final,
            "gauge_step1_max": float(g_first.max()),
            "gauge_final_max": float(g_final.max()),
            "latent_step1_norm_mean": None if z_gt is None else float(np.linalg.norm(z_first - z_gt, axis=1).mean()),
            "latent_final_norm_mean": None if z_gt is None else float(np.linalg.norm(z_final - z_gt, axis=1).mean()),
            "label_latent_defined": z_gt is not None,
        })
        print(json.dumps(rows[-1]))

    (out / "first_step.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
