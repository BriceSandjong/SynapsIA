from __future__ import annotations

from typing import Any

from duckduckgo_search import DDGS


def search_web_and_youtube(
        query: str,
        max_web: int = 4,
        max_videos: int = 3,
) -> dict[str, list[dict[str, str]]]:
    """Recherche des sources web et des vidéos YouTube explicatives (sans clé API)."""
    web_results: list[dict[str, str]] = []
    youtube_results: list[dict[str, str]] = []

    try:
        with DDGS() as ddgs:
            # Sources web / articles / documentation
            for r in ddgs.text(query, max_results=max_web):
                web_results.append(
                    {
                        "title": r.get("title", ""),
                        "url": r.get("href", ""),
                        "snippet": r.get("body", ""),
                    }
                )

            # Vidéos YouTube explicatives
            yt_query = f"site:youtube.com {query} explication cours"
            for r in ddgs.text(yt_query, max_results=max_videos):
                url = r.get("href", "")
                if "youtube.com/watch" in url or "youtu.be/" in url:
                    youtube_results.append(
                        {
                            "title": r.get("title", ""),
                            "url": url,
                            "snippet": r.get("body", ""),
                        }
                    )
    except Exception:
        # Si pas d'internet ou rate-limit, le RAG local continue de fonctionner normalement
        pass

    return {"web": web_results, "youtube": youtube_results}


def format_web_context(research: dict[str, list[dict[str, str]]]) -> str:
    parts: list[str] = []

    if research["web"]:
        web_lines = [
            f"- {item['title']} ({item['url']}) : {item['snippet']}"
            for item in research["web"]
        ]
        parts.append("Sources Web trouvées :\n" + "\n".join(web_lines))

    if research["youtube"]:
        yt_lines = [
            f"- {item['title']} ({item['url']})"
            for item in research["youtube"]
        ]
        parts.append("Vidéos YouTube explicatives :\n" + "\n".join(yt_lines))

    return "\n\n".join(parts)