"""Tool registry: exactly three tools, all timeout-guarded.

* ``web_search``  -- DuckDuckGo web search (free)
* ``code_exec``   -- run a Python snippet in a sandboxed subprocess
* ``scratchpad``  -- sandboxed file read/write for cross-step memory (custom)
"""

from __future__ import annotations

from .code_exec import code_exec
from .scratchpad import scratchpad
from .web_search import web_search

# Bound to the LLM via ``bind_tools`` and dispatched by the tool_executor node.
TOOLS = [web_search, code_exec, scratchpad]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}

__all__ = ["TOOLS", "TOOLS_BY_NAME", "web_search", "code_exec", "scratchpad"]
