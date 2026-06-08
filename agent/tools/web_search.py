"""Web search tool backed by DuckDuckGo (free, no API key required)."""

from __future__ import annotations

from langchain_core.tools import tool

from .base import ToolTimeout, format_error, run_with_timeout

SEARCH_TIMEOUT_S = 15.0
MAX_RESULTS = 5


def _raw_search(query: str, max_results: int) -> list[dict]:
    """Call ddgs. Imported lazily so the module loads even if ddgs is absent."""
    from ddgs import DDGS  # type: ignore

    with DDGS() as ddgs:
        return list(ddgs.text(query, max_results=max_results))


@tool
def web_search(query: str) -> str:
    """Search the web and return the top results (title, snippet, URL).

    Use this to find current facts, figures, dates, or external information.
    Returns up to five results as a numbered list, or a structured error string
    if the search fails or times out.
    """
    query = (query or "").strip()
    if not query:
        return "[web_search ERROR] ValueError: empty query"

    try:
        results = run_with_timeout(
            _raw_search, SEARCH_TIMEOUT_S, query, MAX_RESULTS
        )
    except ToolTimeout as exc:
        return format_error("web_search", exc)
    except ImportError as exc:
        return format_error("web_search", exc)
    except Exception as exc:
        return format_error("web_search", exc)

    if not results:
        return f"No results found for query: {query!r}"

    lines = []
    for i, r in enumerate(results, 1):
        title = r.get("title", "(no title)")
        body = r.get("body", "").strip()
        href = r.get("href", "")
        lines.append(f"{i}. {title}\n   {body}\n   {href}")
    return "\n".join(lines)
