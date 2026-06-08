"""Custom tool: a sandboxed file scratchpad for cross-step memory.

The agent can ``write`` named notes and ``read`` them back later, giving it a
durable place to stash intermediate results across reasoning steps without
bloating the prompt. All I/O is confined to a single ``workspace`` directory and
path traversal is rejected.
"""

from __future__ import annotations

import os

from langchain_core.tools import tool

from .base import ToolTimeout, format_error, run_with_timeout

IO_TIMEOUT_S = 5.0
MAX_READ_CHARS = 4000

WORKSPACE = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "workspace")
)


def _safe_path(name: str) -> str:
    """Resolve ``name`` inside WORKSPACE, rejecting traversal escapes."""
    if not name or not name.strip():
        raise ValueError("empty file name")
    candidate = os.path.abspath(os.path.join(WORKSPACE, name))
    root = os.path.abspath(WORKSPACE)
    if os.path.commonpath([candidate, root]) != root:
        raise ValueError(f"path {name!r} escapes the workspace sandbox")
    return candidate


def _do_write(name: str, content: str) -> str:
    os.makedirs(WORKSPACE, exist_ok=True)
    path = _safe_path(name)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(content)
    return f"Wrote {len(content)} chars to scratchpad file {name!r}."


def _do_read(name: str) -> str:
    path = _safe_path(name)
    if not os.path.exists(path):
        return f"Scratchpad file {name!r} does not exist yet."
    with open(path, "r", encoding="utf-8") as fh:
        data = fh.read()
    if len(data) > MAX_READ_CHARS:
        data = data[:MAX_READ_CHARS] + "\n...[truncated]"
    return f"Contents of {name!r}:\n{data}"


@tool
def scratchpad(action: str, name: str, content: str = "") -> str:
    """Persist or retrieve notes in a sandboxed workspace (the agent's memory).

    Args:
        action: either "write" or "read".
        name: the note's file name (e.g. "fact1.txt"); confined to the sandbox.
        content: text to store (required when action="write").

    Use "write" to save an intermediate result you'll need later, and "read" to
    recall it. Returns a status/confirmation string or a structured error.
    """
    action = (action or "").strip().lower()
    try:
        if action == "write":
            return run_with_timeout(_do_write, IO_TIMEOUT_S, name, content)
        if action == "read":
            return run_with_timeout(_do_read, IO_TIMEOUT_S, name)
        return f"[scratchpad ERROR] ValueError: unknown action {action!r} (use 'read' or 'write')"
    except ToolTimeout as exc:
        return format_error("scratchpad", exc)
    except (ValueError, OSError) as exc:
        return format_error("scratchpad", exc)
