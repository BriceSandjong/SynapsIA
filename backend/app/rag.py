from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from typing import Any

import httpx

from app.config import settings
from app.vector_store import VectorStore

SYSTEM_PROMPT = (
    "Tu es SynapsIA, un assistant qui répond uniquement à partir des notes et documents "
    "fournis dans le contexte. Réponds de façon claire et structurée en français. "
    "Cite toujours le nom du fichier source entre crochets (ex. [cours_ia.pdf]). "
    "Si l'information n'est pas dans le contexte, dis-le honnêtement."
)


def build_context(hits: list[dict[str, Any]]) -> str:
    """Formate les passages retrouvés en bloc de contexte lisible pour le LLM."""
    if not hits:
        return "Aucun document pertinent trouvé."
    blocks = [
        f"Source : [{h['source']} | chunk {h['chunk_index'] + 1} | score {h['score']}]\n{h['text']}"
        for h in hits
    ]
    return "\n\n---\n\n".join(blocks)


async def _stream_ollama(prompt: str) -> AsyncGenerator[str, None]:
    url = f"{settings.ollama_base_url.rstrip('/')}/api/chat"
    payload = {
        "model": settings.ollama_model,
        "stream": True,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    }

    async with httpx.AsyncClient(timeout=120.0) as client:
        async with client.stream("POST", url, json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line:
                    continue
                data = json.loads(line)
                token = data.get("message", {}).get("content", "")
                if token:
                    yield token


async def _stream_openai_compatible(prompt: str) -> AsyncGenerator[str, None]:
    if not settings.llm_api_key:
        raise ValueError("LLM_API_KEY manquante dans la configuration (.env).")

    url = f"{settings.llm_api_base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.llm_api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": settings.llm_model,
        "stream": True,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    }

    async with httpx.AsyncClient(timeout=120.0) as client:
        async with client.stream("POST", url, headers=headers, json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                raw = line.removeprefix("data:").strip()
                if raw == "[DONE]":
                    break
                data = json.loads(raw)
                choices = data.get("choices", [])
                if choices:
                    token = choices[0].get("delta", {}).get("content", "")
                    if token:
                        yield token


async def ask_rag(
        store: VectorStore,
        question: str,
        top_k: int = 5,
) -> tuple[list[dict[str, Any]], AsyncGenerator[str, None]]:
    """Retourne les sources pertinentes et un flux asynchrone de la réponse."""
    hits = store.search(question, top_k=top_k)
    context = build_context(hits)
    prompt = f"Contexte :\n{context}\n\nQuestion : {question}"

    if settings.llm_provider == "openai":
        stream = _stream_openai_compatible(prompt)
    else:
        stream = _stream_ollama(prompt)

    return hits, stream