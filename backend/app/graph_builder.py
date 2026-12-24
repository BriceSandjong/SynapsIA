from __future__ import annotations

from typing import Any

import numpy as np

from app.config import settings
from app.vector_store import VectorStore

# Palette de couleurs par type de fichier pour un rendu 3D lisible
FILE_TYPE_COLORS: dict[str, str] = {
    "pdf": "#ff5f6d",
    "pptx": "#f7b733",
    "docx": "#4facfe",
    "md": "#00f2fe",
    "txt": "#a8ff78",
    "png": "#c471ed",
    "jpg": "#c471ed",
    "jpeg": "#c471ed",
    "webp": "#c471ed",
}


def build_knowledge_graph(
        store: VectorStore,
        threshold: float = settings.similarity_threshold,
        max_links_per_node: int = 4,
) -> dict[str, list[dict[str, Any]]]:
    """Construit les nœuds et les liens sémantiques du graphe 3D à partir de ChromaDB."""
    data = store.get_all_items()
    ids: list[str] = data["ids"]
    documents: list[str] = data["documents"]
    metadatas: list[dict[str, Any]] = data["metadatas"]
    embeddings = data["embeddings"]

    if not ids:
        return {"nodes": [], "links": []}

    nodes: list[dict[str, Any]] = []
    for cid, doc, meta in zip(ids, documents, metadatas):
        file_type = meta.get("file_type", "txt")
        source = meta.get("source", "inconnu")
        chunk_index = meta.get("chunk_index", 0)
        preview = doc[:160].replace("\n", " ").strip()
        if len(doc) > 160:
            preview += "..."

        nodes.append(
            {
                "id": cid,
                "label": f"{source} (#{chunk_index + 1})",
                "source": source,
                "file_type": file_type,
                "chunk_index": chunk_index,
                "preview": preview,
                "text": doc,
                "color": FILE_TYPE_COLORS.get(file_type, "#38bdf8"),
                "val": 1.0,
            }
        )

    # Calcul matriciel de la similarité cosinus (rapide grâce à NumPy)
    matrix = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    normalized = matrix / norms
    sim_matrix = normalized @ normalized.T

    # On garde les connexions les plus pertinentes au-dessus du seuil
    link_counts = [0] * len(ids)
    candidates: list[tuple[float, int, int]] = []
    n = len(ids)

    for i in range(n):
        for j in range(i + 1, n):
            score = float(sim_matrix[i, j])
            if score >= threshold:
                candidates.append((score, i, j))

    # Trie par similarité décroissante pour prioriser les liens les plus forts
    candidates.sort(key=lambda item: item[0], reverse=True)

    links: list[dict[str, Any]] = []
    for score, i, j in candidates:
        if link_counts[i] >= max_links_per_node or link_counts[j] >= max_links_per_node:
            continue
        links.append(
            {
                "source": ids[i],
                "target": ids[j],
                "weight": round(score, 4),
            }
        )
        link_counts[i] += 1
        link_counts[j] += 1

    # Les nœuds les plus connectés deviennent légèrement plus gros dans la galaxie 3D
    for idx, count in enumerate(link_counts):
        nodes[idx]["val"] = 1.0 + count * 0.45

    return {"nodes": nodes, "links": links}