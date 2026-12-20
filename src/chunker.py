from __future__ import annotations

from dataclasses import dataclass

from src.pdf import PageText

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200


@dataclass
class Chunk:
    chunk_index: int
    page_start: int
    page_end: int
    chapter: str | None
    content: str


def chunk_pages(
    pages: list[PageText],
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    buffer = ""
    page_start: int | None = None
    page_end: int | None = None
    chapter: str | None = None

    def flush() -> None:
        nonlocal buffer, page_start, page_end, chapter
        text = buffer.strip()
        if not text or page_start is None or page_end is None:
            buffer = ""
            return
        chunks.append(
            Chunk(
                chunk_index=len(chunks),
                page_start=page_start,
                page_end=page_end,
                chapter=chapter,
                content=text,
            )
        )
        if overlap > 0 and len(text) > overlap:
            buffer = text[-overlap:]
            page_start = page_end
        else:
            buffer = ""
            page_start = None
        page_end = None

    for page in pages:
        page_text = page.text.strip()
        if not page_text:
            continue
        if page_start is None:
            page_start = page.page_number
            chapter = page.chapter
        page_end = page.page_number
        if page.chapter:
            chapter = page.chapter

        paragraphs = [p.strip() for p in page_text.split("\n\n") if p.strip()]
        if not paragraphs:
            paragraphs = [page_text]

        for paragraph in paragraphs:
            candidate = f"{buffer}\n\n{paragraph}".strip() if buffer else paragraph
            if len(candidate) <= chunk_size:
                buffer = candidate
                continue
            if buffer:
                flush()
                page_start = page.page_number
                page_end = page.page_number
                chapter = page.chapter
            if len(paragraph) <= chunk_size:
                buffer = paragraph if not buffer else f"{buffer}\n\n{paragraph}".strip()
                continue
            start = 0
            while start < len(paragraph):
                end = min(start + chunk_size, len(paragraph))
                piece = paragraph[start:end].strip()
                if piece:
                    buffer = piece
                    flush()
                    page_start = page.page_number
                    page_end = page.page_number
                    chapter = page.chapter
                if end >= len(paragraph):
                    break
                start = max(end - overlap, start + 1)

    flush()
    return chunks
