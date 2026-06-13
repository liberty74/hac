"""Shared inference helpers (threshold from train_bread calibration)."""

from __future__ import annotations

import json
from pathlib import Path


def spoiled_threshold_for_model(model_path: Path) -> float:
    cal = model_path.parent / f"{model_path.stem}_calibration.json"
    if not cal.is_file():
        return 0.5
    data = json.loads(cal.read_text(encoding="utf-8"))
    return float(data.get("spoiled_threshold", 0.5))
