"""VQA task — visual question answering via Qwen2.5-VL-7B.

Input:  image_path + question text
Output: short answer string

Reuses the existing QwenVLAdapter subprocess.  Each question is sent
as an independent request to the worker (no multi-question batching).

GT is NOT stored in VqaOutput — evaluator loads it independently.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import yaml

from gdino_system.adapters.qwen_vl_adapter import QwenVLAdapter
from gdino_system.tasks.vqa.schemas import VqaOutput

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default VQA prompt (minimal, short-answer)
# ---------------------------------------------------------------------------

DEFAULT_VQA_PROMPT = (
    "Answer the following question about this remote sensing image "
    "with only the shortest correct answer. Do not provide an explanation.\n"
    "\n"
    "Question: {question}\n"
    "\n"
    "Answer:"
)


class VqaTask:
    """Visual question answering via Qwen2.5-VL-7B.

    Usage::

        task = VqaTask()
        result = task.run("/path/img.png", "What color is the vehicle?")
        print(result.answer)
    """

    def __init__(
        self,
        adapter: Optional[QwenVLAdapter] = None,
        python: Optional[Path] = None,
        worker_script: Optional[Path] = None,
        model_path: Optional[Path] = None,
        max_new_tokens: int = 20,
        paths_config: Optional[Path] = None,
    ):
        if adapter is not None:
            self._adapter = adapter
            self._owns_adapter = False
        else:
            py, ws, mp = python, worker_script, model_path
            if paths_config is not None or not all([py, ws, mp]):
                py, ws, mp = _resolve_paths(
                    python=python,
                    worker_script=worker_script,
                    model_path=model_path,
                    paths_config=paths_config,
                )
            self._adapter = QwenVLAdapter(
                python=py, worker_script=ws, model_path=mp,
            )
            self._owns_adapter = True

        self._max_new_tokens = max_new_tokens

    # ------------------------------------------------------------------
    # Single-sample API
    # ------------------------------------------------------------------

    def run(
        self,
        image_path: str,
        question: str,
        sample_id: str = "",
        question_type: str = "",
        question_id: int = 0,
        image_id: str = "",
        max_new_tokens: Optional[int] = None,
    ) -> VqaOutput:
        """Answer a single VQA question.

        Args:
            image_path: Path to the image file.
            question: The question text.
            sample_id: Optional identifier.
            question_type: VRSBench type label.
            question_id: VRSBench question_id.
            image_id: VRSBench image_id.
            max_new_tokens: Override default max tokens.

        Returns:
            VqaOutput with the model's answer.
        """
        t0 = time.perf_counter()
        tokens = max_new_tokens or self._max_new_tokens
        sid = sample_id or f"{image_id}_{question_id}"
        # question is the full instruction (prompt template already applied
        # by build_vqa_input.py or caller)
        instruction = question or DEFAULT_VQA_PROMPT.format(question="Describe this image.")

        try:
            self._adapter.start()
            result = self._adapter.caption(
                image=Path(image_path),
                instruction=instruction,
                mode="detailed_caption",
                max_new_tokens=tokens,
                request_id=sid,
            )
        except FileNotFoundError as e:
            return VqaOutput.error_output(
                sample_id=sid, image_path=image_path, question=question,
                question_type=question_type, question_id=question_id,
                image_id=image_id, error=f"image_not_found: {e}",
            )
        except RuntimeError as e:
            return VqaOutput.error_output(
                sample_id=sid, image_path=image_path, question=question,
                question_type=question_type, question_id=question_id,
                image_id=image_id, error=str(e),
            )
        except Exception as e:
            logger.exception("VQA failed for %s", sid)
            return VqaOutput.error_output(
                sample_id=sid, image_path=image_path, question=question,
                question_type=question_type, question_id=question_id,
                image_id=image_id, error=str(e),
            )

        elapsed = time.perf_counter() - t0

        return VqaOutput(
            sample_id=sid,
            image_path=image_path,
            status=result.get("status", "error"),
            question=question,
            question_type=question_type,
            question_id=question_id,
            image_id=image_id,
            answer=result.get("caption", "").strip(),
            metrics={
                "elapsed_seconds": round(elapsed, 4),
                "max_new_tokens": tokens,
                "generated_tokens": result.get("generated_tokens"),
                "hit_max_new_tokens": result.get("hit_max_new_tokens"),
            },
            error=result.get("error"),
        )

    # ------------------------------------------------------------------
    # Batch API (JSONL in -> JSONL out)
    # ------------------------------------------------------------------

    def run_batch(
        self,
        input_jsonl: Path,
        output_jsonl: Path,
        limit: int = 0,
        resume: bool = False,
    ) -> Dict[str, Any]:
        """Run VQA on a JSONL file of questions.

        Args:
            input_jsonl: JSONL with {id, images, instruction, metadata, ...}
            output_jsonl: Where to write VQA results.
            limit: If > 0, only process first N non-skipped samples.
            resume: Skip sample_ids already in output_jsonl with status=="success".

        Returns:
            Summary dict.
        """
        with input_jsonl.open("r", encoding="utf-8") as fh:
            samples = [json.loads(line) for line in fh if line.strip()]
        if limit > 0:
            samples = samples[:limit]

        completed_ids: Set[str] = set()
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        if resume and output_jsonl.exists():
            with output_jsonl.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        if rec.get("status") == "success":
                            completed_ids.add(rec.get("sample_id", ""))
                    except json.JSONDecodeError:
                        continue
            logger.info(
                "Resume: %d sample(s) already completed, will skip",
                len(completed_ids),
            )

        t_start = time.perf_counter()
        processed = 0
        skipped = 0
        errors = 0

        self._adapter.start()
        try:
            with output_jsonl.open("a" if resume else "w", encoding="utf-8") as out_fh:
                for idx, sample in enumerate(samples, start=1):
                    sample_id = sample["id"]
                    if sample_id in completed_ids:
                        skipped += 1
                        continue

                    image_path = _resolve_image(
                        input_jsonl.parent, sample["images"][0]
                    )
                    instruction = sample["instruction"]
                    question_text = sample.get("question", instruction)
                    meta = sample.get("metadata", {})
                    question_type = meta.get("question_type", "")
                    question_id = meta.get("question_id", 0)
                    image_id = meta.get("image_id", "")

                    result = self.run(
                        image_path=str(image_path),
                        question=instruction,
                        sample_id=sample_id,
                        question_type=question_type,
                        question_id=question_id,
                        image_id=image_id,
                        max_new_tokens=sample.get("max_new_tokens"),
                    )
                    # Override the stored question field with the clean question text
                    if question_text != instruction:
                        result.question = question_text

                    out_fh.write(
                        json.dumps(result.to_dict(), ensure_ascii=False) + "\n"
                    )
                    out_fh.flush()
                    processed += 1
                    if result.status == "error":
                        errors += 1

                    if processed % 10 == 0 or idx == len(samples):
                        elapsed = time.perf_counter() - t_start
                        rate = processed / max(elapsed, 0.1)
                        logger.info(
                            "[%d/%d] processed=%d skipped=%d errors=%d "
                            "rate=%.1f q/s",
                            idx, len(samples), processed, skipped, errors, rate,
                        )
        finally:
            if self._owns_adapter:
                self._adapter.stop()

        elapsed = time.perf_counter() - t_start
        summary = {
            "total": len(samples),
            "processed": processed,
            "skipped": skipped,
            "errors": errors,
            "elapsed_sec": round(elapsed, 1),
        }
        logger.info("VQA batch complete: %s", summary)
        return summary


def _resolve_paths(
    python: Optional[Path] = None,
    worker_script: Optional[Path] = None,
    model_path: Optional[Path] = None,
    paths_config: Optional[Path] = None,
) -> tuple:
    """Resolve Qwen-VL paths: constructor args > paths.local.yaml."""
    if paths_config is None:
        project_root = Path(__file__).resolve().parent.parent.parent.parent
        paths_config = project_root / "configs" / "paths.local.yaml"
    if not paths_config.is_file():
        raise FileNotFoundError(
            f"Paths config not found: {paths_config}"
        )
    with paths_config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    qwen_cfg = cfg.get("qwen_vl", {})
    if not qwen_cfg:
        raise KeyError(
            f"No 'qwen_vl' section found in {paths_config}"
        )
    resolved_python = python or Path(qwen_cfg["python"])
    resolved_model = model_path or Path(qwen_cfg["model"])
    project_root = Path(__file__).resolve().parent.parent.parent.parent
    resolved_worker = worker_script or Path(qwen_cfg.get(
        "worker_script",
        str(project_root / "gdino_system" / "workers" / "qwen_vl_worker.py"),
    ))
    for name, p in [("python", resolved_python), ("model", resolved_model),
                     ("worker_script", resolved_worker)]:
        if not p.exists():
            raise FileNotFoundError(
                f"Qwen-VL {name} not found: {p}"
            )
    return resolved_python, resolved_worker, resolved_model


def _resolve_image(base_dir: Path, rel: str) -> Path:
    p = Path(rel)
    if p.is_absolute():
        return p
    resolved = base_dir / p
    if resolved.exists():
        return resolved
    return p