"""Evaluation helpers (COCO protocol only)."""

from __future__ import annotations

from .coco import MAX_DETS, Metrics, evaluate_predictions, load_predictions

__all__ = ["MAX_DETS", "Metrics", "evaluate_predictions", "load_predictions"]
