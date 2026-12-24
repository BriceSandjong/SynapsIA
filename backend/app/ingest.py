from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import fitz  # PyMuPDF
from docx import Document as DocxDocument
from pptx import Presentation

from app.config import settings

# Initialisation paresseuse (lazy) de l'OCR pour ne pas ralentir le démarrage de l'API
_ocr_engine = None


def _get_ocr_engine():
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR

        _ocr_engine = RapidOCR()
    return _ocr_engine


@dataclass
class TextChunk:
    """Représente un morceau de texte issu d'un document, avec ses métadonnées."""

    chunk_id: str
    text: str
    source: str
    file_type: str
    chunk_index: int


def clean_text(raw: str) -> str:
    """Normalise les espaces et sauts de ligne parasites."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_into_chunks(
        text: str,
        chunk_size: int = settings.chunk_size,
        overlap: int = settings.chunk_overlap,
) -> list[str]:
    """Découpe un texte long en morceaux qui se chevauchent légèrement."""
    cleaned = clean_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - overlap)

    while start < len(cleaned):
        end = start + chunk_size
        fragment = cleaned[start:end]

        # Essaie de couper proprement sur un espace ou un saut de ligne
        if end < len(cleaned):
            last_break = max(fragment.rfind("\n"), fragment.rfind(". "), fragment.rfind(" "))
            if last_break > chunk_size // 2:
                end = start + last_break + 1
                fragment = cleaned[start:end]

        fragment = fragment.strip()
        if fragment:
            chunks.append(fragment)

        if end >= len(cleaned):
            break
        start += step

    return chunks


# --- Extracteurs par type de fichier ---

def _extract_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _extract_pdf(path: Path) -> str:
    pages: list[str] = []
    with fitz.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            page_text = page.get_text("text").strip()
            if page_text:
                pages.append(f"[Page {i}]\n{page_text}")
    return "\n\n".join(pages)


def _extract_pptx(path: Path) -> str:
    prs = Presentation(str(path))
    slides_text: list[str] = []

    for i, slide in enumerate(prs.slides, start=1):
        parts: list[str] = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                txt = shape.text_frame.text.strip()
                if txt:
                    parts.append(txt)

        # Récupère aussi les notes du présentateur (souvent très utiles sur les cours)
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(f"[Notes]\n{notes}")

        if parts:
            slides_text.append(f"[Slide {i}]\n" + "\n".join(parts))

    return "\n\n".join(slides_text)


def _extract_docx(path: Path) -> str:
    doc = DocxDocument(str(path))
    parts: list[str] = [p.text.strip() for p in doc.paragraphs if p.text.strip()]

    for table in doc.tables:
        for row in table.rows:
            row_txt = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_txt:
                parts.append(row_txt)

    return "\n\n".join(parts)


def _extract_image(path: Path) -> str:
    ocr = _get_ocr_engine()
    result, _ = ocr(str(path))
    if not result:
        return ""
    lines = [item[1].strip() for item in result if len(item) >= 2 and item[1].strip()]
    return "\n".join(lines)


EXTRACTORS: dict[str, Callable[[Path], str]] = {
    ".md": _extract_text_file,
    ".txt": _extract_text_file,
    ".pdf": _extract_pdf,
    ".pptx": _extract_pptx,
    ".docx": _extract_docx,
    ".png": _extract_image,
    ".jpg": _extract_image,
    ".jpeg": _extract_image,
    ".webp": _extract_image,
}

SUPPORTED_EXTENSIONS: tuple[str, ...] = tuple(EXTRACTORS.keys())


def ingest_file(file_path: Path) -> list[TextChunk]:
    """Extrait, nettoie et découpe un fichier supporté en une liste de TextChunk."""
    ext = file_path.suffix.lower()
    extractor = EXTRACTORS.get(ext)
    if extractor is None:
        raise ValueError(
            f"Format non supporté : {ext}. Formats acceptés : {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    raw_text = extractor(file_path)
    raw_chunks = split_into_chunks(raw_text)

    return [
        TextChunk(
            chunk_id=f"{file_path.name}::chunk_{idx}",
            text=chunk_text,
            source=file_path.name,
            file_type=ext.lstrip("."),
            chunk_index=idx,
        )
        for idx, chunk_text in enumerate(raw_chunks)
    ]