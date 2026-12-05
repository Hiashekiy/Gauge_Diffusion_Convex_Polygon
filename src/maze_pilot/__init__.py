"""Pilot data generation for the orthogonal-maze trajectory dataset.

This package turns a subset of ``data/dataset/`` into trajectory samples with
per-point convex safe regions, a corridor-constrained optimized GT path and an
independent exact validation report.  It reuses the installed
``pathsafe-ellipse`` 3.0.0 package for ellipse inference and convex-region
construction; nothing in this package re-implements those algorithms.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
