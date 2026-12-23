"""Robust SAM3 worker client (runs in the GDINO environment).

Spawns ``sam3_worker.py`` as a persistent subprocess (JSON-lines over
stdin/stdout) and adds the resilience guarantees the raw protocol lacks:

- **request_id matching**: every request carries a unique id (the caller's
  ``request_id`` if provided, otherwise a client-generated one); responses
  are matched against it. A stale response from a previously timed-out
  request is *dropped*, never attributed to the current request.
- **timeout**: a request exceeding its deadline aborts the read and the
  worker is **restarted**, so a late response cannot pollute later reads.
- **crash detection**: EOF on stdout (worker died / OOM-killed) triggers a
  restart instead of failing every subsequent request.
- **OOM self-heal**: an error response that mentions out-of-memory restarts
  the worker (clean VRAM) and retries the request.
- **bounded retries**: each request is retried across at most
  ``max_restarts`` restarts before giving up (returns ``None``).

The worker reloads the ~3.45 GB SAM3 checkpoint on every restart
(~27 s), which is the price of self-healing; callers should log/tolerate
it.
"""

from __future__ import annotations

import json
import logging
import os
import select
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# Substrings that mark an OOM-ish worker error (case-insensitive match).
_OOM_PATTERNS = (
    "out of memory",
    "cannot allocate memory",
    "cuda out of memory",
    "cuda oom",
    "resource exhausted",
    "enomem",
    "not enough memory",
    "cuda error: out of memory",
)


def _looks_like_oom(text: str) -> bool:
    t = (text or "").lower()
    return any(p in t for p in _OOM_PATTERNS)


class Sam3WorkerClient:
    """Persistent SAM3 worker subprocess with self-healing request handling."""

    def __init__(
        self,
        python: str,
        worker_script: str | Path,
        stderr_path: str | Path | None = None,
        timeout_s: float = 180.0,
        max_restarts: int = 3,
        extra_env: Optional[Dict[str, str]] = None,
    ):
        self._python = str(python)
        self._script = str(worker_script)
        self._timeout = timeout_s
        self._max_restarts = max_restarts
        self._stderr_path = Path(stderr_path) if stderr_path else None
        self._extra_env = dict(extra_env or {})
        self._err_fh: Any = None
        self._proc: Optional[subprocess.Popen] = None
        self._seq = 0
        self._restarts = 0

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Spawn the worker and verify it answers ``ping``."""
        self._spawn()
        pong = self.request({"action": "ping"}, timeout_s=30.0)
        if pong is None or pong.get("status") != "ok":
            raise RuntimeError(
                f"SAM3 worker ping failed after {self._restarts} restart(s)")
        logger.info("SAM3 worker ready (pid=%d, restarts=%d)",
                    self._proc.pid if self._proc else -1, self._restarts)

    def stop(self) -> None:
        """Graceful shutdown (quit → wait → kill). Idempotent."""
        proc, err = self._proc, self._err_fh
        self._proc, self._err_fh = None, None
        if proc is not None:
            try:
                if proc.poll() is None:
                    try:
                        proc.stdin.write('{"action": "quit"}\n')
                        proc.stdin.flush()
                    except Exception:
                        pass
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5)
                elif proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)
            except Exception:  # pragma: no cover - best effort
                try:
                    proc.kill()
                except Exception:
                    pass
        if err is not None:
            try:
                err.close()
            except Exception:
                pass

    def close(self) -> None:
        self.stop()

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    # ------------------------------------------------------------------
    # request / response
    # ------------------------------------------------------------------

    def request(
        self,
        payload: Dict[str, Any],
        timeout_s: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """Send one request; return the matching response.

        Returns ``None`` only after all restart-retries are exhausted
        (timeout / crash / repeated OOM). The worker is restarted on any
        of those conditions so no stale response survives into the next
        request.
        """
        timeout = timeout_s if timeout_s is not None else self._timeout
        for _ in range(self._max_restarts + 1):
            if not self.is_running:
                self._spawn()

            req_id = str(payload.get("request_id") or f"c{self._seq}")
            self._seq += 1
            body = dict(payload)
            body["request_id"] = req_id

            if not self._send(body):
                self._restart()
                continue

            resp = self._read_matching(req_id, timeout)
            if resp is None:
                # timeout or worker EOF -> restart so no late line can
                # be misread as the next request's response.
                logger.warning("SAM3 request %s: timeout/no-response; restarting worker", req_id)
                self._restart()
                continue

            if resp.get("status") == "error" and _looks_like_oom(
                str(resp.get("error", ""))
            ):
                logger.warning("SAM3 OOM (%s); restarting worker and retrying request %s",
                               resp.get("error"), req_id)
                self._restart()
                continue

            return resp

        logger.error("SAM3 request failed after %d restart(s); giving up", self._restarts)
        return None

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------

    def _spawn(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if self._err_fh is None:
            self._err_fh = (
                open(self._stderr_path, "ab")
                if self._stderr_path
                else open(os.devnull, "ab")
            )
        env = dict(os.environ)
        env.update(self._extra_env)
        env["PYTHONUNBUFFERED"] = "1"
        self._proc = subprocess.Popen(
            [self._python, self._script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._err_fh,
            text=True,
            bufsize=1,
            env=env,
        )
        logger.info("SAM3 worker spawned pid=%d (restart count=%d)",
                    self._proc.pid, self._restarts)

    def _restart(self) -> None:
        self._restarts += 1
        self.stop()
        self._spawn()

    def _send(self, body: Dict[str, Any]) -> bool:
        if self._proc is None or self._proc.stdin is None:
            return False
        try:
            self._proc.stdin.write(json.dumps(body, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
            return True
        except (BrokenPipeError, OSError, ValueError):
            return False

    def _read_matching(
        self, req_id: str, timeout: float
    ) -> Optional[Dict[str, Any]]:
        """Read responses until one matching ``req_id`` arrives.

        Stale responses (from earlier timed-out requests of a previous
        worker incarnation are impossible because we restart on timeout;
        this protects against any other reordering) are dropped.
        Returns ``None`` on timeout or EOF.
        """
        if self._proc is None or self._proc.stdout is None:
            return None
        deadline = time.monotonic() + timeout
        while True:
            remain = deadline - time.monotonic()
            if remain <= 0:
                return None
            ready, _, _ = select.select([self._proc.stdout], [], [], remain)
            if not ready:
                return None
            line = self._proc.stdout.readline()
            if not line:
                return None  # EOF — worker died
            line = line.strip()
            if not line:
                continue
            try:
                resp = json.loads(line)
            except json.JSONDecodeError:
                continue
            if resp.get("request_id") == req_id:
                return resp
            logger.warning("dropping stale SAM3 response for request_id=%r",
                           resp.get("request_id"))
            continue
