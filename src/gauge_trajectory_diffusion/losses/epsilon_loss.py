"""Masked noise-prediction loss."""

from __future__ import annotations

import torch


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of ``values (B, N)`` over the valid points, never over padding."""
    if values.shape != mask.shape:
        raise ValueError(f"values {tuple(values.shape)} and mask {tuple(mask.shape)} differ")
    weight = mask.to(values.dtype)
    denom = weight.sum()
    if float(denom) <= 0.0:
        raise ValueError("mask selects no valid point")
    return (values * weight).sum() / denom


def epsilon_mse(eps_hat: torch.Tensor, eps: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """``mean_valid ||eps - eps_hat||^2`` over trajectory points."""
    if eps_hat.shape != eps.shape:
        raise ValueError(f"eps_hat {tuple(eps_hat.shape)} and eps {tuple(eps.shape)} differ")
    return masked_mean((eps_hat - eps).pow(2).sum(dim=-1), mask)
