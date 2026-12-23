"""SAM3 adapter — subprocess bridge from GDINO environment to SAM3 environment.

This module runs in the GDINO environment.  It launches the SAM3 worker
(``sam3_worker.py``) as a subprocess using the SAM3 Python, and delegates
the actual request/response handling to
:class:`gdino_system.adapters.sam3_worker_client.Sam3WorkerClient`, which
adds request_id matching, timeouts, crash/OOM self-healing and bounded
restarts (see its docstring).

Defaults are resolved relative to this repo (portable); override via the
constructor for other machines, or set the ``SAM3_PYTHON`` env var.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from gdino_system.adapters.sam3_worker_client import Sam3WorkerClient

logger = logging.getLogger(__name__)

# Repo layout: <repo>/gdino_remote_sensing/gdino_system/adapters/sam3_adapter.py
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SAM3_PROJECT = _REPO_ROOT / "sam3"
_WORKER_SCRIPT = _REPO_ROOT / "gdino_remote_sensing" / "gdino_system" / "workers" / "sam3_worker.py"

# This machine's SAM3 venv (WORK_LOG §1); override via env var or constructor.
_DEFAULT_SAM3_PYTHON = os.environ.get(
    "SAM3_PYTHON", "/home/asus/venvs/sam3/bin/python"
)


class SAM3Adapter:
    """Manages a SAM3 subprocess for mask generation.

    Usage::

        adapter = SAM3Adapter()
        adapter.start()
        result = adapter.segment(image_path, box_cxcywh_norm, output_mask, output_vis)
        adapter.stop()
    """

    def __init__(
        self,
        python: Optional[Path] = None,
        worker_script: Optional[Path] = None,
        timeout: float = 120.0,
    ):
        self._python = str(python) if python else _DEFAULT_SAM3_PYTHON
        self._worker_script = str(worker_script or _WORKER_SCRIPT)
        self._timeout = timeout
        self._client: Optional[Sam3WorkerClient] = None
        self._stderr_path: Optional[Path] = None

    def start(self, stderr_log: Optional[Path] = None) -> None:
        """Launch SAM3 worker subprocess (and verify it answers ping)."""
        if self._client is not None and self._client.is_running:
            return
        if stderr_log is None:
            stderr_log = Path("/tmp/sam3_worker_stderr.log")
        self._stderr_path = stderr_log
        self._client = Sam3WorkerClient(
            python=self._python,
            worker_script=self._worker_script,
            stderr_path=stderr_log,
            timeout_s=self._timeout,
            # Belt-and-suspenders: make `import sam3` resolvable even without
            # an editable install.
            extra_env={"PYTHONPATH": str(_SAM3_PROJECT)},
        )
        self._client.start()

    def stop(self) -> None:
        """Gracefully stop SAM3 worker."""
        if self._client is not None:
            self._client.stop()
            self._client = None
        logger.info("SAM3 worker stopped")

    def segment(
        self,
        image: Path,
        box_cxcywh_norm: List[float],
        output_mask: Optional[Path] = None,
        output_vis: Optional[Path] = None,
        request_id: str = "",
    ) -> Dict[str, Any]:
        """Send segment request to SAM3 worker. Returns response dict.

        Raises RuntimeError if the worker fails after all restart retries.
        """
        if self._client is None:
            raise RuntimeError("SAM3 worker not started — call start() first")
        request = {
            "action": "segment",
            "request_id": request_id,
            "image": str(image),
            "box_cxcywh_norm": box_cxcywh_norm,
            "output_mask": str(output_mask or Path("/tmp/sam3_mask.png")),
            "output_vis": str(output_vis or Path("/tmp/sam3_vis.png")),
        }
        resp = self._client.request(request, timeout_s=self._timeout)
        if resp is None:
            raise RuntimeError(
                "SAM3 worker failed after restart retries "
                f"(timeout/crash/OOM). stderr: {self._stderr_path}"
            )
        return resp

    @property
    def is_running(self) -> bool:
        return self._client is not None and self._client.is_running
