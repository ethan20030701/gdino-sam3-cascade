"""Grounding task schemas — validated output structures."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class GroundingOutput:
    """Standard output for a single grounding sample.

    Fields match the validated segmentation Stage 1 output for backward compatibility.
    """

    sample_id: str
    image_path: str
    image_width: int
    image_height: int
    query: str
    status: str  # "success" | "no_prediction" | "error"

    # Raw predictions
    boxes_xyxy: List[List[float]] = field(default_factory=list)
    scores: List[float] = field(default_factory=list)
    phrases: List[str] = field(default_factory=list)
    adjusted_scores: List[float] = field(default_factory=list)

    # Selection
    selected_index: int = -1
    selected_box_xyxy: Optional[List[float]] = None
    selected_score: float = 0.0

    # Bookkeeping
    no_prediction: bool = False
    metrics: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task": "grounding",
            "status": self.status,
            "sample_id": self.sample_id,
            "image_path": self.image_path,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "query": self.query,
            "boxes_xyxy": self.boxes_xyxy,
            "scores": self.scores,
            "phrases": self.phrases,
            "adjusted_scores": self.adjusted_scores,
            "selected_index": self.selected_index,
            "selected_box_xyxy": self.selected_box_xyxy,
            "selected_score": self.selected_score,
            "no_prediction": self.no_prediction,
            "metrics": self.metrics,
            "error": self.error,
        }