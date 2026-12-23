"""Coordinate conversion utilities for the GDINO → SAM3 pipeline.

GDINO produces bounding boxes in **pixel xyxy** format (absolute coordinates).
SAM3 expects boxes in **normalized cxcywh** format ([0,1] range, center-x, center-y, width, height).

All conversions MUST:
  - Validate input length == 4.
  - Reject NaN, Inf, zero-area, and negative-area boxes.
  - Clamp coordinates to image boundaries before normalizing.
  - Return values clipped to [0, 1].
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple


def xyxy_absolute_to_cxcywh_normalized(
    box_xyxy: Tuple[float, float, float, float],
    image_width: int,
    image_height: int,
) -> Tuple[float, float, float, float]:
    """Convert pixel xyxy → normalized cxcywh (required by SAM3).

    Args:
        box_xyxy: (x1, y1, x2, y2) in pixel coordinates.
        image_width: Image width in pixels.
        image_height: Image height in pixels.

    Returns:
        (cx, cy, w, h) — all in [0, 1], normalized by image dimensions.

    Raises:
        ValueError: If box is invalid (wrong length, NaN, Inf, zero/negative area, reversed order).
    """
    _validate_box(box_xyxy, image_width, image_height)

    x1, y1, x2, y2 = box_xyxy

    # Clamp to image boundaries
    x1 = max(0.0, min(float(image_width), x1))
    y1 = max(0.0, min(float(image_height), y1))
    x2 = max(0.0, min(float(image_width), x2))
    y2 = max(0.0, min(float(image_height), y2))

    # Enforce x1 < x2, y1 < y2 after clamping
    if x1 >= x2 or y1 >= y2:
        raise ValueError(
            f"Box has zero or negative area after clamping: "
            f"xyxy=({x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f}) "
            f"image=({image_width}x{image_height})"
        )

    cx = ((x1 + x2) / 2.0) / image_width
    cy = ((y1 + y2) / 2.0) / image_height
    w = (x2 - x1) / image_width
    h = (y2 - y1) / image_height

    # Clip to [0, 1]
    cx = max(0.0, min(1.0, cx))
    cy = max(0.0, min(1.0, cy))
    w = max(0.0, min(1.0, w))
    h = max(0.0, min(1.0, h))

    return (cx, cy, w, h)


def _validate_box(
    box_xyxy: Tuple[float, float, float, float],
    image_width: int,
    image_height: int,
) -> None:
    """Validate a box tuple before conversion.

    Raises ValueError for:
      - Wrong length
      - NaN or Inf values
      - x1 >= x2 or y1 >= y2 (zero or negative area)
    """
    if len(box_xyxy) != 4:
        raise ValueError(f"Box must have exactly 4 elements, got {len(box_xyxy)}: {box_xyxy}")

    if image_width <= 0 or image_height <= 0:
        raise ValueError(f"Image dimensions must be positive: {image_width}x{image_height}")

    for i, v in enumerate(box_xyxy):
        if math.isnan(v):
            raise ValueError(f"Box coordinate [{i}] is NaN: {box_xyxy}")
        if math.isinf(v):
            raise ValueError(f"Box coordinate [{i}] is Inf: {box_xyxy}")

    x1, y1, x2, y2 = box_xyxy
    if x1 >= x2 or y1 >= y2:
        raise ValueError(
            f"Box has zero or negative area: "
            f"x1={x1} >= x2={x2} or y1={y1} >= y2={y2}"
        )


def _clamp_to_image(
    x1: float, y1: float, x2: float, y2: float,
    image_width: int, image_height: int,
) -> Tuple[float, float, float, float]:
    """Clamp box coordinates to image boundaries."""
    return (
        max(0.0, min(float(image_width), x1)),
        max(0.0, min(float(image_height), y1)),
        max(0.0, min(float(image_width), x2)),
        max(0.0, min(float(image_height), y2)),
    )
