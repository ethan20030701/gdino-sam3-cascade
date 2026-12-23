"""Detection label mapping — prompt parsing and label_id → class_name resolution.

GroundingDINO with ``tokens_positive=-1`` uses ``run_ner()`` to extract
noun phrases from the caption string.  Each extracted phrase becomes a
class, and ``pred_instances.labels`` (integer) indexes into this phrase list.

For detection prompts formatted as ``"class1 . class2 . class3 ."``,
the noun-phrase order reliably matches the prompt order — we parse the
prompt ourselves to build the mapping.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

DEFAULT_SEPARATOR = " . "


def parse_class_prompt(
    prompt: str,
    separator: str = DEFAULT_SEPARATOR,
) -> List[str]:
    """Split a detection class prompt into individual class names.

    Args:
        prompt: Detection prompt, e.g. ``"vehicle . ship . airplane ."``.
        separator: Token that separates class names (default ``" . "``).

    Returns:
        List of trimmed, non-empty class names in prompt order.

    Examples:
        >>> parse_class_prompt("vehicle .")
        ['vehicle']
        >>> parse_class_prompt("vehicle . ship . airplane .")
        ['vehicle', 'ship', 'airplane']
        >>> parse_class_prompt("storage tank .")
        ['storage tank']
    """
    if not prompt or not prompt.strip():
        return []

    # Strip trailing separator for clean split
    cleaned = prompt.strip()
    while cleaned.endswith(separator.strip()):
        cleaned = cleaned[: -len(separator.strip())].strip()

    parts = cleaned.split(separator)
    return [p.strip() for p in parts if p.strip()]


def map_label_ids(
    raw_label_ids: List[int],
    class_names: List[str],
) -> Tuple[List[str], List[str]]:
    """Map integer label IDs to human-readable class names.

    Args:
        raw_label_ids: Integer labels from ``pred_instances.labels``.
        class_names: Parsed class names from the prompt.

    Returns:
        (labels, phrases) — both lists of strings, same length as raw_label_ids.

    Mapping rules:
      - 0 <= id < len(class_names) → ``class_names[id]``
      - id out of range → ``"unknown_label_{id}"``
    """
    labels: List[str] = []
    phrases: List[str] = []

    for lid in raw_label_ids:
        if 0 <= lid < len(class_names):
            name = class_names[lid]
        else:
            name = f"unknown_label_{lid}"
        labels.append(name)
        phrases.append(name)

    return labels, phrases
