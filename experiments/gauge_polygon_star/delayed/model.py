"""One conditional denoiser with two independently-nullable condition streams.

    X_t ───────────────> State Encoder ──────────────┐
    t ─────────────────> Time Embedding ─────────────┤
    S_t / Null_S ──────> Star Condition Encoder ─────┤
    G_t / Null_G ──────> Polygon Edge Encoder ───────┤
                                                     v
                                        Shared Denoiser -> epsilon_hat

The shared denoiser is the project's existing :class:`MLPDenoiser` (same
``data_dim = 20`` state, same FiLM residual blocks, same time embedding), so its
weights are shape-compatible with the existing checkpoints and can be warm
started -- see :func:`load_backbone_from_checkpoint`.  Only the condition path is
new: two encoders, two learnable Null tokens (plan section 1: ``Null_S`` and
``Null_G`` are independent, never a single shared zero vector) and a fusion MLP
that produces the ``cond_dim`` embedding the backbone expects.

Feature normalisation (plan section 1.2): the polygon's face offsets ``d_j`` and
the reference point ``c`` are divided by the fixed canvas size, exactly like the
existing dataset encoder.  The Gauge computation never sees these normalised
values - it always uses the raw pixel-space ``a_j, d_j, c``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from ..models.denoiser import MLPDenoiser
from .config import PolygonConditionConfig, StarConditionConfig


def _mlp(n_in: int, n_hidden: int, n_out: int, n_layers: int = 2) -> nn.Sequential:
    layers: list[nn.Module] = []
    last = n_in
    for _ in range(n_layers):
        layers += [nn.Linear(last, n_hidden), nn.SiLU()]
        last = n_hidden
    layers.append(nn.Linear(last, n_out))
    return nn.Sequential(*layers)


class StarConditionEncoder(nn.Module):
    """``(o_x, o_y, sin theta, cos theta, r)`` -> embedding."""

    def __init__(self, cfg: StarConditionConfig) -> None:
        super().__init__()
        self.out_dim = int(cfg.out_dim)
        self.net = _mlp(int(cfg.n_inputs), int(cfg.hidden), self.out_dim)

    def forward(self, star_feats: torch.Tensor) -> torch.Tensor:
        return self.net(star_feats)


class PolygonEdgeEncoder(nn.Module):
    """Masked edge set ``{(a_j, d_j)}`` plus the reference point ``c`` -> embedding."""

    def __init__(self, cfg: PolygonConditionConfig) -> None:
        super().__init__()
        self.out_dim = int(cfg.out_dim)
        self.include_reference_point = bool(cfg.include_reference_point)
        self.edge_mlp = _mlp(int(cfg.n_edge_features), int(cfg.edge_hidden), int(cfg.edge_hidden))
        pooled = 2 * int(cfg.edge_hidden)
        if self.include_reference_point:
            self.ref_mlp = _mlp(2, max(int(cfg.edge_hidden) // 2, 8), max(int(cfg.edge_hidden) // 2, 8))
            pooled += max(int(cfg.edge_hidden) // 2, 8)
        else:
            self.ref_mlp = None
        self.out = nn.Sequential(nn.Linear(pooled, self.out_dim), nn.SiLU())

    @staticmethod
    def _pool(h: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Masked mean/max over the edge axis.

        The fill value is a large *finite* negative constant rather than
        ``finfo.min``: with a completely masked edge set (a sample whose polygon
        generation failed) ``finfo.min`` overflows the following linear layer to
        ``-inf`` and poisons the whole embedding.  Fully masked rows come out as
        zero instead.
        """
        m = mask.unsqueeze(-1)
        counts = m.sum(dim=1).clamp(min=1.0)
        mean = (h * m).sum(dim=1) / counts
        fill = torch.where(m > 0, torch.zeros_like(h), torch.full_like(h, -1.0e4))
        pool_max = (h + fill).max(dim=1).values
        empty = (mask.sum(dim=1) == 0).unsqueeze(-1)
        return torch.where(empty, torch.zeros_like(mean), mean), torch.where(
            empty, torch.zeros_like(pool_max), pool_max
        )

    def forward(self, edge_feats: torch.Tensor, edge_mask: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        h = self.edge_mlp(edge_feats) * edge_mask.unsqueeze(-1)
        mean, pool_max = self._pool(h, edge_mask)
        parts = [mean, pool_max]
        if self.ref_mlp is not None:
            parts.append(self.ref_mlp(ref))
        return self.out(torch.cat(parts, dim=-1))


class DelayedDenoiser(nn.Module):
    """epsilon_theta(X_t, t, S_t, G_t) with two independent Null tokens."""

    def __init__(
        self,
        model_cfg: dict,
        star_cfg: StarConditionConfig | None = None,
        poly_cfg: PolygonConditionConfig | None = None,
        fuse_hidden: int | None = None,
    ) -> None:
        super().__init__()
        star_cfg = star_cfg or StarConditionConfig()
        poly_cfg = poly_cfg or PolygonConditionConfig()
        self.backbone = MLPDenoiser(
            data_dim=int(model_cfg["data_dim"]),
            cond_dim=int(model_cfg["cond_dim"]),
            hidden=int(model_cfg["hidden"]),
            n_blocks=int(model_cfg["n_blocks"]),
            time_dim=int(model_cfg["time_dim"]),
            dropout=float(model_cfg.get("dropout", 0.0)),
        )
        self.star_enc = StarConditionEncoder(star_cfg)
        self.poly_enc = PolygonEdgeEncoder(poly_cfg)
        self.null_star = nn.Parameter(torch.zeros(self.star_enc.out_dim))
        self.null_poly = nn.Parameter(torch.zeros(self.poly_enc.out_dim))
        cond_dim = int(model_cfg["cond_dim"])
        fused = self.star_enc.out_dim + self.poly_enc.out_dim
        self.fuse = nn.Sequential(
            nn.Linear(fused, fuse_hidden or cond_dim),
            nn.SiLU(),
            nn.Linear(fuse_hidden or cond_dim, cond_dim),
        )
        # Zero-init the fusion head: at step 0 the fused embedding is a single
        # constant, so a warm-started backbone starts out as an *unconditioned*
        # denoiser instead of being driven by a random condition embedding.  This
        # only affects initialisation; the read-out layer trains immediately.
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)
        # ---- v3 §9.2：后期桥的速度头与 log λ 嵌入
        self.log_lambda_enc = nn.Sequential(
            nn.Linear(1, int(model_cfg["hidden"])),
            nn.SiLU(),
            nn.Linear(int(model_cfg["hidden"]), cond_dim),
        )
        # 初始时 log λ 不改变条件（zero-init 的最后一层），后期训练再打开
        nn.init.zeros_(self.log_lambda_enc[-1].weight)
        nn.init.zeros_(self.log_lambda_enc[-1].bias)
        self.post_out = nn.Linear(int(model_cfg["hidden"]), int(model_cfg["data_dim"]))
        nn.init.zeros_(self.post_out.weight)
        nn.init.zeros_(self.post_out.bias)
        #: tau ∈ [0,1] → 时间嵌入的有效分辨率（TimestepEmbedding 用对数频率）
        self.bridge_time_scale = 1000.0

    # -------------------------------------------------------------- encoders
    @property
    def star_dim(self) -> int:
        return int(self.star_enc.out_dim)

    @property
    def poly_dim(self) -> int:
        return int(self.poly_enc.out_dim)

    def star_embedding(self, star_feats: torch.Tensor) -> torch.Tensor:
        return self.star_enc(star_feats)

    def polygon_embedding(self, edge_feats: torch.Tensor, edge_mask: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return self.poly_enc(edge_feats, edge_mask, ref)

    def null_star_embedding(self, batch: int, device=None, dtype=None) -> torch.Tensor:
        return self.null_star.to(device=device, dtype=dtype).unsqueeze(0).expand(batch, -1)

    def null_polygon_embedding(self, batch: int, device=None, dtype=None) -> torch.Tensor:
        return self.null_poly.to(device=device, dtype=dtype).unsqueeze(0).expand(batch, -1)

    def fuse_condition(self, star_emb: torch.Tensor, poly_emb: torch.Tensor) -> torch.Tensor:
        return self.fuse(torch.cat([star_emb, poly_emb], dim=-1))

    # ----------------------------------------------------------- convenience
    def condition(
        self,
        batch: int,
        star_feats: torch.Tensor | None = None,
        edge_feats: torch.Tensor | None = None,
        edge_mask: torch.Tensor | None = None,
        ref: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fused embedding; ``star_feats=None`` / ``edge_feats=None`` mean Null."""
        device = self.null_star.device
        dtype = self.null_star.dtype
        if star_feats is None:
            star_emb = self.null_star_embedding(batch, device, dtype)
        else:
            star_emb = self.star_embedding(star_feats)
        if edge_feats is None:
            poly_emb = self.null_polygon_embedding(batch, device, dtype)
        else:
            poly_emb = self.polygon_embedding(edge_feats, edge_mask, ref)
        return self.fuse_condition(star_emb, poly_emb)

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond_emb: torch.Tensor) -> torch.Tensor:
        return self.backbone(x, t, cond_emb)

    # -------------------------------------------------------- 后期桥的速度头
    def post_condition(self, cond_emb: torch.Tensor, log_lambda: torch.Tensor) -> torch.Tensor:
        """把 ``log lam(tau)`` 加到冻结的 (S_m, G_m) 条件嵌入上（v3 §9.2）。"""
        ll = torch.as_tensor(log_lambda, dtype=cond_emb.dtype, device=cond_emb.device).reshape(-1, 1)
        if ll.shape[0] == 1:
            ll = ll.expand(cond_emb.shape[0], 1)
        return cond_emb + self.log_lambda_enc(ll)

    def forward_post(
        self,
        z: torch.Tensor,
        tau: torch.Tensor,
        cond_emb: torch.Tensor,
        log_lambda: torch.Tensor,
    ) -> torch.Tensor:
        """``v_theta(z_tau, tau, log lam(tau), S_m, G_m)``（Gauge 坐标下的速度）。"""
        cond = self.post_condition(cond_emb, log_lambda)
        tau_t = torch.as_tensor(tau, dtype=z.dtype, device=z.device).reshape(-1)
        if tau_t.numel() == 1:
            tau_t = tau_t.expand(z.shape[0])
        h = self.backbone.trunk(z, tau_t * self.bridge_time_scale, cond)
        return self.post_out(h)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------- adapters
def polygon_condition_tensors(
    normals: torch.Tensor,
    d: torch.Tensor,
    center: torch.Tensor,
    mask: torch.Tensor,
    canvas_size: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(a_j, d_j), c`` -> network features ``(edge (B,M,3), mask, ref (B,2))``."""
    edge = torch.cat([normals, (d / canvas_size).unsqueeze(-1)], dim=-1)
    edge = torch.where(mask.unsqueeze(-1), edge, torch.zeros_like(edge))
    return edge, mask, center / canvas_size


@dataclass
class CompatReport:
    loaded: list[str]
    missing: list[str]
    unexpected: list[str]
    shape_mismatch: list[str]

    @property
    def ok(self) -> bool:
        return not (self.missing or self.unexpected or self.shape_mismatch)

    def as_dict(self) -> dict:
        return {
            "n_loaded": len(self.loaded),
            "missing": self.missing,
            "unexpected": self.unexpected,
            "shape_mismatch": self.shape_mismatch,
            "compatible": self.ok,
        }


def _strip_backbone_prefix(state_dict: dict) -> dict:
    """把整模型 state_dict 的 ``backbone.*`` 键还原为骨干自己的键名。

    训练脚本保存的是 ``DelayedDenoiser.state_dict()``（键带 ``backbone.`` 前缀），
    而 ``model.backbone.load_state_dict`` 需要无前缀的键。
    """
    prefix = "backbone."
    if not state_dict or not any(k.startswith(prefix) for k in state_dict):
        return state_dict
    return {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}


def audit_backbone_state(model: DelayedDenoiser, state_dict: dict) -> CompatReport:
    """Check a plain ``MLPDenoiser`` state dict against the backbone (no loading)."""
    state_dict = _strip_backbone_prefix(state_dict)
    target = model.backbone.state_dict()
    loaded, missing, unexpected, mismatch = [], [], [], []
    for key, tensor in state_dict.items():
        if key not in target:
            unexpected.append(key)
            continue
        if tuple(target[key].shape) != tuple(tensor.shape):
            mismatch.append(f"{key}: {tuple(tensor.shape)} != {tuple(target[key].shape)}")
            continue
        loaded.append(key)
    for key in target:
        if key not in state_dict:
            missing.append(key)
    return CompatReport(loaded, missing, unexpected, mismatch)


def load_backbone_from_checkpoint(model: DelayedDenoiser, path: str, key: str = "model") -> dict:
    """Warm start the shared denoiser only; raises if anything is incompatible."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if key not in ckpt:
        raise KeyError(f"checkpoint {path} has no {key!r} entry (keys: {sorted(ckpt)})")
    state = _strip_backbone_prefix(ckpt[key])
    report = audit_backbone_state(model, state)
    if not report.ok:
        raise ValueError(
            "shared-denoiser weights are not shape compatible with this checkpoint: "
            f"{report.as_dict()}"
        )
    model.backbone.load_state_dict(state, strict=True)
    return {
        "checkpoint": str(path),
        "entry": key,
        "source_method": ckpt.get("method"),
        "source_epoch": ckpt.get("epoch"),
        "source_val_loss": ckpt.get("val_loss"),
        "n_tensors_loaded": len(report.loaded),
        "report": report.as_dict(),
    }

def load_model_state(model: "DelayedDenoiser", path: str, key: str = "model") -> dict:
    """宽松加载整模型权重（用于 v2 -> v3 的 ``--init``）。

    只加载形状一致的张量；``log_lambda_enc`` / ``post_out`` 等 v3 新增参数保持初始化值。
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if key not in ckpt:
        raise KeyError(f"checkpoint {path} has no {key!r} entry (keys: {sorted(ckpt)})")
    state = ckpt[key]
    target = model.state_dict()
    matched, skipped = {}, []
    for name, tensor in state.items():
        cand = name
        if cand not in target and name.startswith("backbone."):
            cand = name[len("backbone."):]
        if cand in target and tuple(target[cand].shape) == tuple(tensor.shape):
            matched[cand] = tensor
        else:
            skipped.append(name)
    model.load_state_dict(matched, strict=False)
    return {
        "checkpoint": str(path),
        "entry": key,
        "n_loaded": len(matched),
        "n_skipped": len(skipped),
        "skipped": skipped[:20],
        "fresh": [k for k in target if k not in matched][:20],
    }
