from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.config import settings
from app.graph_builder import build_knowledge_graph
from app.ingest import SUPPORTED_EXTENSIONS, ingest_file
from app.rag import ask_rag
from app.vector_store import VectorStore

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="API locale et cloud-ready du Second Cerveau 3D SynapsIA.",
)

# Autorise le futur frontend React (Vite en local + déploiement web)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Instance unique de la base vectorielle partagée par les routes
store = VectorStore()


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Question posée au Second Cerveau")
    top_k: int = Field(default=5, ge=1, le=20)


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Vérifie que l'API tourne et indique le mode LLM actif."""
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "llm_provider": settings.llm_provider,
        "supported_extensions": list(SUPPORTED_EXTENSIONS),
        "indexed_chunks": store.collection.count(),
    }


@app.post("/upload")
async def upload_files(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    """Reçoit un ou plusieurs fichiers, les découpe et les indexe dans ChromaDB."""
    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)

        for upload in files:
            filename = upload.filename or "document.txt"
            ext = Path(filename).suffix.lower()

            if ext not in SUPPORTED_EXTENSIONS:
                errors.append(
                    {
                        "file": filename,
                        "error": f"Format non supporté ({ext}).",
                    }
                )
                continue

            dest = tmp_path / filename
            try:
                with dest.open("wb") as buffer:
                    shutil.copyfileobj(upload.file, buffer)

                chunks = ingest_file(dest)
                added = store.add_chunks(chunks)
                results.append(
                    {
                        "file": filename,
                        "file_type": ext.lstrip("."),
                        "chunks_indexed": added,
                    }
                )
            except Exception as exc:
                errors.append({"file": filename, "error": str(exc)})
            finally:
                await upload.close()

    if not results and errors:
        raise HTTPException(status_code=400, detail={"errors": errors})

    return {"indexed": results, "errors": errors}


@app.get("/sources")
def list_sources() -> dict[str, list[dict[str, Any]]]:
    """Liste tous les fichiers actuellement indexés et leur nombre de chunks."""
    data = store.get_all_items()
    grouped: dict[str, dict[str, Any]] = {}

    for meta in data["metadatas"]:
        source = meta.get("source", "inconnu")
        file_type = meta.get("file_type", "txt")
        if source not in grouped:
            grouped[source] = {
                "source": source,
                "file_type": file_type,
                "chunks": 0,
            }
        grouped[source]["chunks"] += 1

    return {"sources": sorted(grouped.values(), key=lambda x: x["source"].lower())}


@app.delete("/sources/{source_name}")
def delete_source(source_name: str) -> dict[str, str]:
    """Supprime un document et tous ses vecteurs de la base locale."""
    store.delete_source(source_name)
    return {"deleted": source_name}


@app.get("/graph")
def get_graph(
        threshold: float = Query(default=settings.similarity_threshold, ge=0.0, le=1.0),
        max_links: int = Query(default=4, ge=1, le=20),
) -> dict[str, list[dict[str, Any]]]:
    """Retourne les nœuds et les liens sémantiques pour le graphe 3D."""
    return build_knowledge_graph(
        store,
        threshold=threshold,
        max_links_per_node=max_links,
    )


@app.post("/chat")
async def chat_with_brain(payload: ChatRequest) -> StreamingResponse:
    """Envoie les sources pertinentes puis la réponse du LLM en streaming (SSE)."""
    hits, token_stream = await ask_rag(store, payload.question, top_k=payload.top_k)

    async def event_generator() -> AsyncGenerator[str, None]:
        # 1. Envoie d'abord les nœuds sources pour illuminer immédiatement le graphe 3D
        sources_event = json.dumps({"type": "sources", "sources": hits}, ensure_ascii=False)
        yield f"data: {sources_event}\n\n"

        # 2. Stream ensuite la réponse token par token
        try:
            async for token in token_stream:
                token_event = json.dumps({"type": "token", "content": token}, ensure_ascii=False)
                yield f"data: {token_event}\n\n"
        except Exception as exc:
            error_event = json.dumps({"type": "error", "message": str(exc)}, ensure_ascii=False)
            yield f"data: {error_event}\n\n"

        yield 'data: {"type": "done"}\n\n'

    return StreamingResponse(event_generator(), media_type="text/event-stream")