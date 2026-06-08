from __future__ import annotations

import concurrent.futures
from typing import Callable, TypeVar

T = TypeVar("T")


class ToolTimeout(Exception):
    """Raised when a tool exceeds its allotted wall-clock time."""


def run_with_timeout(fn: Callable[..., T], timeout: float, *args, **kwargs) -> T:
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(fn, *args, **kwargs)
        try:
            return future.result(timeout=timeout)
        except concurrent.futures.TimeoutError as exc:
            raise ToolTimeout(
                f"Tool timed out after {timeout:.0f}s"
            ) from exc


def format_error(tool: str, exc: Exception) -> str:
    return f"[{tool} ERROR] {type(exc).__name__}: {exc}"
