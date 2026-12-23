"""Grounding task — referring-expression box selection via GDINO."""

from gdino_system.tasks.grounding.task import GroundingTask
from gdino_system.tasks.grounding.postprocess import pick_final_box, compute_adjusted_scores
from gdino_system.tasks.grounding.schemas import GroundingOutput

__all__ = ["GroundingTask", "pick_final_box", "compute_adjusted_scores", "GroundingOutput"]