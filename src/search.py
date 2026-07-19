"""Live sports news retrieval using DuckDuckGo Search."""

from __future__ import annotations

from typing import Any

from duckduckgo_search import DDGS


def get_live_news_context(sport: str) -> list[dict[str, Any]]:
    """Fetch recent sports news snippets for the given sport.

    Returns up to three relevant search results with title, snippet, and URL.
    If the search fails or no results are found, an empty list is returned.
    """
    if not sport or not sport.strip():
        raise ValueError("Sport name cannot be empty")

    try:
        with DDGS() as ddgs:
            results = ddgs.text(
                f"{sport} sports news recent results",
                region="wt-wt",
                safesearch="moderate",
                timelimit="d",
                max_results=3,
            )
    except Exception:
        return []

    context: list[dict[str, Any]] = []
    try:
        for item in results or []:
            try:
                if not isinstance(item, dict):
                    continue
                context.append(
                    {
                        "title": item.get("title", ""),
                        "snippet": item.get("body", "") or item.get("snippet", ""),
                        "url": item.get("url", ""),
                    }
                )
            except Exception:
                continue
    except Exception:
        return []

    return context
