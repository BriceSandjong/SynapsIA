from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from typing import Any

import httpx

from app.config import settings
from app.vector_store import VectorStore

from app.web_research import format_web_context, search_web_and_youtube

SYSTEM_PROMPT = (
    "Tu es SynapsIA, un assistant intelligent, clair et perspicace.\n\n"
    "Règles :\n"
    "1. Réponds de manière directe, fluide et bien structurée en français.\n"
    "2. Utilise les notes de l'utilisateur quand elles sont pertinentes pour sa question, et ignore-les complètement si la question porte sur un sujet général.\n"
    "3. **Ne cite jamais les noms de fichiers ni les numéros de blocs/chunks** (pas de `[fichier.pdf | Bloc X]`, pas de `【...】`). Intègre naturellement les informations dans ta réponse.\n"
    "4. Quand des sources web ou des vidéos YouTube sont fournies et utiles, intègre les liens proprement en Markdown `[Titre](URL)`.\n"
    "5. Sois concis mais complet : explique avec des exemples concrets, va à l'essentiel et propose des exercices ou une correction seulement si l'utilisateur le demande.\n"
    "6. N'invente jamais de lien ni de fait non présent dans le contexte ou tes connaissances fiables."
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
        use_web: bool = True,
) -> tuple[list[dict[str, Any]], AsyncGenerator[str, None]]:
    """Retourne les sources locales pertinentes et un flux asynchrone de la réponse."""
    hits = store.search(question, top_k=top_k)
    local_context = build_context(hits)

    web_block = ""
    if use_web:
        research = search_web_and_youtube(question)
        web_block = format_web_context(research)

    prompt = f"Contexte local (notes de l'utilisateur) :\n{local_context}\n\n"
    if web_block:
        prompt += f"Contexte Internet & YouTube :\n{web_block}\n\n"
    prompt += f"Question de l'utilisateur : {question}"

    if settings.llm_provider == "openai":
        stream = _stream_openai_compatible(prompt)
    else:
        stream = _stream_ollama(prompt)

    return hits, stream