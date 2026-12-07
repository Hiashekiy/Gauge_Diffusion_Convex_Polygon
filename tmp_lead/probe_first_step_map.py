
import importlib.util, sys, inspect
from pathlib import Path
import numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon")
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("evmod", ROOT / "scripts" / "evaluate_maze_trajectory.py")
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)

from gauge_trajectory_diffusion.data.maze_samples import scan_samples, load_sample, sample_arrays, collate_maze_samples
from gauge_trajectory_diffusion.geometry.pointwise_gauge import forward, gauge_values

CKPT = ROOT / "outputs" / "trajectory_training_next_frame" / "best.pt"
state = torch.load(CKPT, map_location="cpu", weights_only=False)
process = ev.build_process(state, target_mode=str(state.get("target_mode", "time_varying")))
ctor = inspect.signature(ev.MapConditionedTrajectoryModel.__init__).parameters
model = ev.MapConditionedTrajectoryModel(**{k: v for k, v in state["model_config"].items() if k in ctor})
model.load_state_dict(state["model"]); model.eval()

dirs = scan_samples(ROOT / "outputs" / "maze_dataset_full")
splits = ev.map_level_split([d.name for d in dirs], seed=int(state.get("seed", 20261206)))
chosen = set(splits["test"])
pool = [d for d in dirs if d.name.split("__")[0] in chosen]
by_res = {}
for d in pool:
    occ = np.asarray(sample_arrays(load_sample(d))["occupancy"])
    by_res.setdefault(int(occ.shape[-1]), []).append(d)
picks = [sorted(by_res[k])[0] for k in sorted(by_res)]
print("picked", [(p.name, int(np.asarray(sample_arrays(load_sample(p))["occupancy"]).shape[-1])) for p in picks])

steps = 50
seq = torch.linspace(0, process.num_timesteps - 1, steps + 1).round().long().flip(0)
plan = [("first step t=%d" % int(seq[0]), int(seq[0]), int(seq[1])),
        ("t=%d where the map bends" % int(seq[35]), int(seq[35]), int(seq[36]))]
print("plan", plan)

fig, axes = plt.subplots(2 * len(plan), len(picks), figsize=(4.3 * len(picks), 4.3 * 2 * len(plan)))
if len(picks) == 1:
    axes = axes.reshape(-1, 1)
rows = []
with torch.no_grad():
    for col, d in enumerate(picks):
        data = load_sample(d)
        batch = collate_maze_samples([sample_arrays(data)])
        polys = batch.polys().expand(batch.batch)
        gt = batch.trajectory_gt
        mask = batch.sample_mask
        b = gt.shape[0]
        occ = batch.map_occ[0, 0].cpu().numpy()
        h, w = occ.shape
        res = float(batch.map_meta.resolution)
        for k, (label, t_cur, t_nxt) in enumerate(plan):
            gen = torch.Generator().manual_seed(7)
            q = torch.randn(gt.shape, generator=gen)
            t = torch.tensor([t_cur], dtype=torch.long)
            lam_cur, prog_cur = process.lambda_and_progress(t)
            z_in = process.unstandardise(q)
            u_in, x_in, lam_in, _ = process.denoise_input(q, t, polys)
            t_next = torch.tensor([t_nxt], dtype=torch.long)
            lam_next, prog_next = process.lambda_and_progress(t_next)
            out = model(u_in, x_in, t, prog_cur, batch.map_occ, batch.map_sdf, batch.start_goal,
                        batch.map_meta, mask, t_next=t_next.expand(b), progress_next=prog_next)
            z_pred = process.unstandardise(out)
            x_pred = forward(z_pred, polys, lam_next.reshape(-1))
            g_z_in = float(gauge_values(z_in, polys).max()); g_x_in = float(gauge_values(x_in, polys).max())
            g_z_pred = float(gauge_values(z_pred, polys).max()); g_x_pred = float(gauge_values(x_pred, polys).max())
            shift_in = float((x_in - z_in).norm(dim=-1).max())
            shift_pred = float((x_pred - z_pred).norm(dim=-1).max())
            rmse_cur = float(((x_pred - gt) ** 2).sum(-1)[mask].mean().sqrt())
            rmse_l1 = float(((process.decode(out, polys) - gt) ** 2).sum(-1)[mask].mean().sqrt())
            rows.append((d.name, label, float(lam_in[0]), float(lam_next[0]), g_z_in, g_x_in,
                         g_z_pred, g_x_pred, shift_in, shift_pred, rmse_cur, rmse_l1))
            for j, (before, after, tag, gb, ga, dd) in enumerate([
                (z_in[0].cpu().numpy(), x_in[0].cpu().numpy(), "input state", g_z_in, g_x_in, shift_in),
                (z_pred[0].cpu().numpy(), x_pred[0].cpu().numpy(), "network output", g_z_pred, g_x_pred, shift_pred),
            ]):
                ax = axes[2 * k + j, col]
                ax.imshow(occ, cmap="gray_r", interpolation="nearest", origin="upper",
                          extent=(0.0, w * res, 0.0, h * res), alpha=0.5)
                gtn = gt[0].cpu().numpy()
                ax.plot(gtn[:, 0], gtn[:, 1], color="#1f77b4", lw=1.4, label="GT")
                ax.plot(before[:, 0], before[:, 1], color="#2ca02c", lw=1.2, ls="--", label="before F (raw z)")
                ax.plot(after[:, 0], after[:, 1], color="#d62728", lw=1.4, label="after F (x in lam frame)")
                ax.set_title("%s | %s\nlam %.4g -> %.4g  gauge %.2f -> %.2f  shift %.2f m" % (
                    d.name, label, float(lam_in[0]), float(lam_next[0]), gb, ga, dd), fontsize=6.5)
                ax.set_xticks([]); ax.set_yticks([])
                ax.legend(fontsize=5, loc="upper right")
fig.tight_layout()
out_path = ROOT / "tmp_lead" / "first_step_map.png"
fig.savefig(out_path, dpi=140); plt.close(fig)
print("figure", out_path)
for r in rows:
    print("%-26s %-18s lam %8.4g -> %8.4g | gauge z %.2f x %.2f | pred z %.2f x %.2f | shift %6.2f / %6.2f m | rmse lam_next %.2f  lam1 %.2f" % r)
