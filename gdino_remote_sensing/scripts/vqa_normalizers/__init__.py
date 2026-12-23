"""VRSBench VQA answer normalization — deterministic rule-based.

Normalizers are sourced from the official VRSBench protocol alignment
(finad_qpd_vqa_alignment_61a). Both prediction and ground truth are
normalized before comparison.
"""

from __future__ import annotations

import yaml
from pathlib import Path
from typing import Dict

_NORMALIZER_DIR = Path(__file__).resolve().parent

# Load normalizer mappings
with (_NORMALIZER_DIR / "position_answer_normalizer.yaml").open("r", encoding="utf-8") as f:
    POSITION_NORMALIZER: Dict[str, str] = yaml.safe_load(f)["position_normalizer"]

with (_NORMALIZER_DIR / "direction_answer_normalizer.yaml").open("r", encoding="utf-8") as f:
    DIRECTION_NORMALIZER: Dict[str, str] = yaml.safe_load(f)["direction_normalizer"]

with (_NORMALIZER_DIR / "quantity_answer_normalizer.yaml").open("r", encoding="utf-8") as f:
    QUANTITY_NORMALIZER: Dict[str, str] = yaml.safe_load(f)["quantity_normalizer"]

# All normalizer values should be strings
QUANTITY_NORMALIZER = {k: str(v) for k, v in QUANTITY_NORMALIZER.items()}


def normalize_answer(answer: str, question_type: str) -> str:
    """Normalize a VQA answer for comparison.

    Both prediction and ground truth must be normalized before comparison.

    Args:
        answer: Raw answer string.
        question_type: One of the 12 VRSBench VQA type labels.

    Returns:
        Normalized answer string.
    """
    ans = str(answer).strip().lower()
    if not ans:
        return ""

    if question_type == "object position":
        # Try exact match first, then space->hyphen, then strip -most
        if ans in POSITION_NORMALIZER:
            return POSITION_NORMALIZER[ans]
        hyphenated = ans.replace(" ", "-")
        if hyphenated in POSITION_NORMALIZER:
            return POSITION_NORMALIZER[hyphenated]
        if hyphenated.endswith("-most"):
            stripped = hyphenated[:-5]
            if stripped in POSITION_NORMALIZER:
                return POSITION_NORMALIZER[stripped]
        return ans

    elif question_type == "object direction":
        if ans in DIRECTION_NORMALIZER:
            return DIRECTION_NORMALIZER[ans]
        hyphenated = ans.replace(" ", "-")
        if hyphenated in DIRECTION_NORMALIZER:
            return DIRECTION_NORMALIZER[hyphenated]
        return ans

    elif question_type == "object quantity":
        return QUANTITY_NORMALIZER.get(ans, ans)

    elif question_type == "object existence":
        # Strip trailing punctuation before matching
        stripped = ans.rstrip('.!?,;:\"\'')
        if stripped in ("true", "yes"):
            return "yes"
        if stripped in ("false", "no"):
            return "no"
        return stripped

    elif question_type == "rural or urban":
        stripped = ans.rstrip('.!?,;:\"\'')
        if stripped in ("rural", "urban", "suburban"):
            return stripped
        return stripped

    else:
        # object color, object shape, object size, object category,
        # scene type, image, reasoning — simple case-insensitive
        return ans