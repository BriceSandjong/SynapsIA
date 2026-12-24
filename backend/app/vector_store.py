from __future__ import annotations

from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

from app.config import settings
from app.ingest import TextChunk


class VectorStore:
    """Gestion locale des embeddings et de la base vectorielle ChromaDB."""

    def __init__(self) -> None:
        settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(settings.chroma_dir))
        self.collection = self.client.get_or_create_collection(
            name=settings.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._embedder: SentenceTransformer | None = None

    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = SentenceTransformer(settings.embedding_model)
        return self._embedder

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors = self.embedder.encode(texts, normalize_embeddings=True)
        return vectors.tolist()

    def add_chunks(self, chunks: list[TextChunk]) -> int:
        """Indexe (ou met à jour) une liste de chunks dans ChromaDB."""
        if not chunks:
            return 0

        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [
            {
                "source": c.source,
                "file_type": c.file_type,
                "chunk_index": c.chunk_index,
            }
            for c in chunks
        ]
        embeddings = self.embed_texts(documents)

        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        return len(chunks)

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Recherche les chunks les plus proches sémantiquement de la question."""
        if self.collection.count() == 0:
            return []

        query_vec = self.embed_texts([query])[0]
        results = self.collection.query(
            query_embeddings=[query_vec],
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        hits: list[dict[str, Any]] = []
        ids = results["ids"][0]
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0]

        for cid, doc, meta, dist in zip(ids, docs, metas, distances):
            hits.append(
                {
                    "id": cid,
                    "text": doc,
                    "source": meta["source"],
                    "file_type": meta["file_type"],
                    "chunk_index": meta["chunk_index"],
                    "score": round(1.0 - float(dist), 4),
                }
            )
        return hits

    def get_all_items(self) -> dict[str, Any]:
        """Retourne tous les documents, métadonnées et embeddings (pour le graphe 3D)."""
        if self.collection.count() == 0:
            return {"ids": [], "documents": [], "metadatas": [], "embeddings": []}

        return self.collection.get(
            include=["documents", "metadatas", "embeddings"]
        )

    def delete_source(self, source_name: str) -> None:
        """Supprime tous les chunks associés à un fichier donné."""
        self.collection.delete(where={"source": source_name})