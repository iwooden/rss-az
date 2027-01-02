"""The Ruby engine of 18xx.games as a running program (``g1889_live.rb``), for 1889 live play."""

from __future__ import annotations

import json
import select
import subprocess
import threading
from pathlib import Path
from typing import Any

SCRIPT = Path(__file__).with_name("g1889_live.rb")


class RubyError(RuntimeError):
    """The Ruby program failed, died, or did not answer in time."""


class RubyEngine:
    """Starts ``script`` at the first request, and again after it died. Thread-safe."""

    def __init__(self, script: Path = SCRIPT, timeout: float = 60.0) -> None:
        self._script = script
        self._timeout = timeout
        self._lock = threading.Lock()
        self._process: subprocess.Popen[bytes] | None = None

    def request(self, op: str, **fields: Any) -> dict[str, Any]:
        """The script's answer, one JSON object."""
        line = json.dumps({"op": op, **fields}).encode() + b"\n"
        with self._lock:
            process = self._running()
            assert process.stdin is not None and process.stdout is not None
            try:
                process.stdin.write(line)
                process.stdin.flush()
                ready, _, _ = select.select([process.stdout], [], [], self._timeout)
                reply = process.stdout.readline() if ready else b""
            except OSError as e:
                self._stop()
                raise RubyError(f"{self._script.name} died: {e}") from e
            if not reply:
                self._stop()
                raise RubyError(f"{self._script.name} {'died' if ready else f'gave no answer in {self._timeout:.0f} s'}")
        answer = json.loads(reply)
        if "error" in answer:
            raise RubyError(answer["error"])
        return answer

    def close(self) -> None:
        with self._lock:
            self._stop()

    def _running(self) -> subprocess.Popen[bytes]:
        if self._process is None or self._process.poll() is not None:
            self._stop()
            self._process = subprocess.Popen(["ruby", str(self._script)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        return self._process

    def _stop(self) -> None:
        if self._process is not None:
            self._process.kill()
            self._process.communicate()
            self._process = None
