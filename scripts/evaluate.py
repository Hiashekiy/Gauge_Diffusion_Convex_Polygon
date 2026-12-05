"""CLI entry point for gauge_polygon_star.evaluation.evaluate.

Usage: python scripts/evaluate.py --help
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gauge_polygon_star.evaluation.evaluate import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
