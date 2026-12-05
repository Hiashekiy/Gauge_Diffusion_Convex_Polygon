"""Repair-round tooling (audit + fixes that reuse the existing checkpoints).

Everything here writes to ``outputs/repair_no_retrain/`` and never touches the
original experiment outputs.  No diffusion model is retrained in this package.
"""
