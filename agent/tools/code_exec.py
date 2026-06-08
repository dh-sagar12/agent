from __future__ import annotations

import os
import subprocess
import sys
import tempfile

from langchain_core.tools import tool

EXEC_TIMEOUT_S = 10.0
MAX_OUTPUT_CHARS = 4000


@tool
def code_exec(code: str) -> str:
    """Execute a Python 3 snippet and return its stdout and stderr.

    Use this for calculations, data processing, or algorithmic work instead of
    doing arithmetic in your head. ``print(...)`` whatever you want to see.
    The snippet runs in a fresh subprocess with a hard 10-second timeout.
    """
    code = code or ""
    if not code.strip():
        return "[code_exec ERROR] ValueError: empty code"

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as fh:
            fh.write(code)
            tmp_path = fh.name

        proc = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=EXEC_TIMEOUT_S,
            # Minimal, sandbox-ish environment; no inherited secrets.
            env={"PATH": os.environ.get("PATH", "")},
        )
    except subprocess.TimeoutExpired:
        return f"[code_exec ERROR] TimeoutExpired: exceeded {EXEC_TIMEOUT_S:.0f}s"
    except OSError as exc:
        return f"[code_exec ERROR] {type(exc).__name__}: {exc}"
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                # Temp file cleanup failure is non-fatal; report nothing extra.
                pass

    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    parts = []
    if out:
        parts.append(f"stdout:\n{out}")
    if err:
        parts.append(f"stderr:\n{err}")
    if not parts:
        parts.append("(no output; did you forget to print?)")

    result = "\n".join(parts)
    if len(result) > MAX_OUTPUT_CHARS:
        result = result[:MAX_OUTPUT_CHARS] + "\n...[truncated]"
    return result
