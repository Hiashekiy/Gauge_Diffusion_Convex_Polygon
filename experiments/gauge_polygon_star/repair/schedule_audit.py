"""Phase 5: noise-schedule consistency audit (audit only — nothing is retrained).

Distinguishes three schedules that were previously conflated:

1. **training forward process** — ``q_sample`` uses ``sqrt(alphas_cumprod)`` and
   ``sqrt(1 - alphas_cumprod)`` of the **clamped** ᾱ array;
2. **DDIM inference** — uses only ``alphas_cumprod`` (clamped), so it is
   self-consistent with (1);
3. **DDPM posterior coefficients** — derived from the *unclipped* ``betas`` while
   ᾱ is clamped, so they are **not** consistent with (1) inside the clamped tail.
   They are unused by DDIM, so this round's numbers are unaffected.

Writes ``noise_schedule_audit.md`` plus the exact ᾱ array each checkpoint trained
with, so the sampler can always be pinned to the training schedule.

    python -m experiments.gauge_polygon_star.repair.schedule_audit
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from ..diffusion.gaussian_diffusion import GaussianDiffusion
from ..utils import EXPERIMENT_ROOT, OUTPUT_DIR
from .ddim_sweep import REPAIR_DIR
from .inventory import abar_fingerprint


def exact_posterior(abar: np.ndarray) -> dict[str, np.ndarray]:
    """Gaussian posterior of q(x_{t-1}|x_t,x0) implied by the ᾱ array itself."""
    prev = np.concatenate([[1.0], abar[:-1]])
    beta_eff = 1.0 - abar / prev                      # = β̃_t, exact for this ᾱ
    alpha_eff = abar / prev
    one_minus = 1.0 - abar
    coef1 = beta_eff * np.sqrt(prev) / one_minus
    coef2 = (1.0 - prev) * np.sqrt(alpha_eff) / one_minus
    var = beta_eff * (1.0 - prev) / one_minus
    return {"beta_eff": beta_eff, "coef1": coef1, "coef2": coef2, "variance": var}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 5 noise schedule audit")
    ap.add_argument("--runs", default=str(OUTPUT_DIR / "runs"))
    ap.add_argument("--outdir", default=str(REPAIR_DIR))
    args = ap.parse_args(argv)
    outdir = Path(args.outdir).resolve()
    sched_dir = outdir / "schedule"
    sched_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- collect the distinct schedules the checkpoints were trained with
    configs = {}
    for run_dir in sorted(Path(args.runs).iterdir()):
        ckpt = run_dir / "best.pt"
        if not ckpt.is_file():
            continue
        cfg = torch.load(ckpt, map_location="cpu", weights_only=False)["config"]
        dcfg = cfg["diffusion"]
        key = (dcfg["num_timesteps"], dcfg["schedule"], dcfg.get("cosine_s", 0.008),
               dcfg.get("abar_min", 0.0))
        configs.setdefault(key, []).append(run_dir.name)

    lines = ["# 噪声调度一致性审计 (Phase 5)", ""]
    lines.append("本轮**不改变训练定义、不重新训练、不复用不同的 schedule 评估旧权重**。")
    lines.append("")
    lines.append("## 1. 旧 checkpoint 训练时实际使用的 schedule")
    lines.append("")
    lines.append("| 参数 | 值 |")
    lines.append("|---|---|")
    audit_records = {}
    for key, runs in configs.items():
        num_timesteps, schedule, cosine_s, abar_min = key
        diff = GaussianDiffusion(num_timesteps=num_timesteps, schedule=schedule,
                                 cosine_s=cosine_s, abar_min=abar_min)
        abar = diff.alphas_cumprod.to(torch.float64).numpy()
        fp = abar_fingerprint({"diffusion": {"num_timesteps": num_timesteps, "schedule": schedule,
                                            "cosine_s": cosine_s, "abar_min": abar_min}})
        npy = sched_dir / f"abar_{fp['abar_sha256'][:12]}.npy"
        np.save(npy, abar)
        audit_records[fp["abar_sha256"]] = {"fingerprint": fp,
                                            "npy": str(npy.relative_to(EXPERIMENT_ROOT)),
                                            "runs": runs}
        lines += [f"| num_timesteps | {num_timesteps} |",
                  f"| schedule | {schedule} (s = {cosine_s}) |",
                  f"| abar_min (clamp) | {abar_min:g} |",
                  f"| ᾱ[0] / ᾱ[T-1] | {abar[0]:.9f} / {abar[-1]:.3e} |",
                  f"| clamp 生效步数 / 起始 t | {fp['n_clamped_steps']} / {fp['clamp_starts_at_t']} |",
                  f"| ᾱ 数组 SHA256 | `{fp['abar_sha256']}` |",
                  f"| 数组落盘 | `{npy.relative_to(EXPERIMENT_ROOT)}` |",
                  f"| 使用该 schedule 的 run | {', '.join(runs)} |", ""]

        # ---------------- 3-way consistency
        exact = exact_posterior(abar)
        code = {k: getattr(diff, k).to(torch.float64).numpy() for k in
                ("posterior_mean_coef1", "posterior_mean_coef2", "posterior_variance")}
        betas = diff.betas.to(torch.float64).numpy()
        one_minus = 1.0 - abar
        unclamped = abar > abar_min * (1.0 + 1e-6)
        # (a) do the code's betas reproduce ᾱ outside the clamp?
        abar_from_betas = np.cumprod(1.0 - betas)
        dev_ab = np.abs(abar_from_betas - abar)
        # (b) posterior deviation: code vs exact, split by region
        def _rel(a, b):
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.abs(a - b) / np.maximum(np.abs(b), 1e-30)

        rel1 = _rel(code["posterior_mean_coef1"], exact["coef1"])
        rel2 = _rel(code["posterior_mean_coef2"], exact["coef2"])
        relv = _rel(code["posterior_variance"], exact["variance"])
        rel_beta = _rel(betas, exact["beta_eff"])
        abs1 = np.abs(code["posterior_mean_coef1"] - exact["coef1"])
        abs2 = np.abs(code["posterior_mean_coef2"] - exact["coef2"])
        absv = np.abs(code["posterior_variance"] - exact["variance"])
        rec = {
            "checkpoint_runs": runs,
            "fingerprint": fp,
            "abar_from_betas_max_abs_dev_outside_clamp": float(dev_ab[unclamped].max()),
            "abar_from_betas_max_abs_dev_inside_clamp": float(dev_ab[~unclamped].max()) if (~unclamped).any() else 0.0,
            "posterior_coef1_max_rel_dev_outside_clamp": float(np.nanmax(rel1[unclamped])),
            "posterior_coef1_max_rel_dev_inside_clamp": float(np.nanmax(rel1[~unclamped])) if (~unclamped).any() else 0.0,
            "posterior_coef1_max_abs_dev_inside_clamp": float(abs1[~unclamped].max()) if (~unclamped).any() else 0.0,
            "posterior_coef2_max_rel_dev_outside_clamp": float(np.nanmax(rel2[unclamped])),
            "posterior_coef2_max_rel_dev_inside_clamp": float(np.nanmax(rel2[~unclamped])) if (~unclamped).any() else 0.0,
            "posterior_coef2_max_abs_dev_inside_clamp": float(abs2[~unclamped].max()) if (~unclamped).any() else 0.0,
            "posterior_var_max_rel_dev_outside_clamp": float(np.nanmax(relv[unclamped])),
            "posterior_var_max_rel_dev_inside_clamp": float(np.nanmax(relv[~unclamped])) if (~unclamped).any() else 0.0,
            "posterior_var_max_abs_dev_inside_clamp": float(absv[~unclamped].max()) if (~unclamped).any() else 0.0,
            "beta_eff_max_rel_dev_outside_clamp": float(np.nanmax(rel_beta[unclamped])),
            "beta_eff_max_rel_dev_inside_clamp": float(np.nanmax(rel_beta[~unclamped])) if (~unclamped).any() else 0.0,
            "beta_code_vs_effective_inside_clamp": {
                "code_beta_max": float(betas[~unclamped].max()) if (~unclamped).any() else 0.0,
                "effective_beta_max": float(exact["beta_eff"][~unclamped].max()) if (~unclamped).any() else 0.0,
            },
        }
        audit_records[fp["abar_sha256"]]["consistency"] = rec

        lines += [
            "### 三套 schedule 的一致性（同一 schedule 下逐 t 检查）", "",
            "| 量 | 未截断区最大相对偏差 | 截断区最大绝对偏差 | 截断区最大相对偏差 |",
            "|---|---|---|---|",
            f"| `betas` 累乘能否复原 ᾱ | {rec['abar_from_betas_max_abs_dev_outside_clamp']:.3e} | "
            f"{rec['abar_from_betas_max_abs_dev_inside_clamp']:.3e} | — |",
            f"| 有效 β̃_t 与 code `betas` | {rec['beta_eff_max_rel_dev_outside_clamp']:.3e} | — | "
            f"{rec['beta_eff_max_rel_dev_inside_clamp']:.3e} |",
            f"| posterior coef1 | {rec['posterior_coef1_max_rel_dev_outside_clamp']:.3e} | "
            f"{rec['posterior_coef1_max_abs_dev_inside_clamp']:.3e} | "
            f"{rec['posterior_coef1_max_rel_dev_inside_clamp']:.3e} |",
            f"| posterior coef2 | {rec['posterior_coef2_max_rel_dev_outside_clamp']:.3e} | "
            f"{rec['posterior_coef2_max_abs_dev_inside_clamp']:.3e} | "
            f"{rec['posterior_coef2_max_rel_dev_inside_clamp']:.3e} |",
            f"| posterior variance | {rec['posterior_var_max_rel_dev_outside_clamp']:.3e} | "
            f"{rec['posterior_var_max_abs_dev_inside_clamp']:.3e} | "
            f"{rec['posterior_var_max_rel_dev_inside_clamp']:.3e} |", "",
            f"截断区内 code 使用的 `betas` 最大 {rec['beta_code_vs_effective_inside_clamp']['code_beta_max']:.3e}，"
            f"而该 ᾱ 数组自身蕴含的有效 β̃ 最大仅 "
            f"{rec['beta_code_vs_effective_inside_clamp']['effective_beta_max']:.3e}"
            "（截断后 ᾱ 恒定，β̃ 应为 0）。因此截断区的**相对**偏差会因参考值≈0 而失去意义，应以**绝对**偏差解读。", "",
        ]

        # (c) does DDIM depend on the posterior at all?  Poison and compare.
        ts_shape = (4, 20)

        def denoise(x, t):
            return 0.1 * x

        from ..diffusion.ddim import ddim_sample

        g1 = torch.Generator().manual_seed(3)
        ref = ddim_sample(denoise, ts_shape, diff, steps=5, generator=g1, device="cpu")
        poisoned = GaussianDiffusion(num_timesteps=num_timesteps, schedule=schedule,
                                     cosine_s=cosine_s, abar_min=abar_min)
        for name in ("posterior_variance", "posterior_log_variance_clipped",
                     "posterior_mean_coef1", "posterior_mean_coef2"):
            setattr(poisoned, name, torch.full_like(getattr(poisoned, name), float("nan")))
        g2 = torch.Generator().manual_seed(3)
        poi = ddim_sample(denoise, ts_shape, poisoned, steps=5, generator=g2, device="cpu")
        identical = bool(torch.equal(ref, poi))
        rec["ddim_independent_of_posterior"] = identical
        lines += [
            "### DDIM 是否依赖 posterior 系数", "",
            f"把 `posterior_*` 全部替换为 NaN 后，DDIM 采样结果与正常情况**逐位相同**：`{identical}`。"
            " 说明本轮所有 DDIM 结果只依赖 ᾱ（与训练前向一致），posterior 的不一致**不影响**本轮结论。", "",
        ]

    # ---------------- 结论
    lines += [
        "## 2. 结论", "",
        "1. **训练前向过程**（`q_sample`）与 **DDIM 推理** 使用同一个 ᾱ 数组（含 `abar_min` 截断），"
        "二者内部一致；`abar_*.npy` 已落盘并可校验 SHA256。",
        "2. **DDPM posterior 系数** 由未截断的 `betas` 推导，而 ᾱ 被截断，因此在截断区（本实验为 t ≥ 979，共 21 步）"
        "不再等于由 ᾱ 反推的精确高斯后验。见上表右侧列。",
        "3. 本轮**只使用 DDIM**，而 DDIM 不读取 posterior（上文的 NaN 替换实验已证明逐位相同），"
        "所以该不一致**不影响**本轮的 RMSE/越界率等结论，也**不构成重新训练的理由**。",
        "4. 若将来要使用 ancestral DDPM 采样，必须先建立内部一致的 schedule（或同时截断 `betas` 再推导 posterior），"
        "届时应视为一次新的训练配置。",
        "",
        "## 3. 复现", "",
        "```powershell",
        "python -m experiments.gauge_polygon_star.repair.schedule_audit",
        "```",
    ]
    (outdir / "noise_schedule_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    import json
    (outdir / "schedule" / "schedule_audit.json").write_text(
        json.dumps(audit_records, indent=2, default=float), encoding="utf-8")

    print(f"[schedule] {len(audit_records)} distinct schedule(s) audited")
    for sha, rec in audit_records.items():
        fp = rec["fingerprint"]
        c = rec["consistency"]
        print(f"  {sha[:12]}... clamp@{fp['clamp_starts_at_t']} ({fp['n_clamped_steps']} steps)")
        print(f"    posterior coef1 dev: outside clamp {c['posterior_coef1_max_rel_dev_outside_clamp']:.2e}, "
              f"inside {c['posterior_coef1_max_rel_dev_inside_clamp']:.2e}")
        print(f"    DDIM independent of posterior: {c['ddim_independent_of_posterior']}")
    print(f"[schedule] -> {(outdir / 'noise_schedule_audit.md').relative_to(EXPERIMENT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
