from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil

from src.chunker import chunk_pages
from src.db import ensure_schema, get_connection
from src.embedder import TextEmbedder
from src.pdf import extract_pages

UPLOAD_DIR = Path(__file__).resolve().parent.parent / "data" / "uploads"


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ingest_pdf(
    pdf_path: str | Path,
    embedder: TextEmbedder | None = None,
    force: bool = False,
) -> dict:
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    ensure_schema()
    content_hash = file_hash(path)
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, filename FROM documents WHERE content_hash = %s",
                (content_hash,),
            )
            existing = cur.fetchone()
            if existing and not force:
                return {
                    "status": "skipped",
                    "document_id": existing[0],
                    "filename": existing[1],
                    "chunks": 0,
                    "pages": 0,
                }
            document_id = existing[0] if existing and force else None
            if document_id is not None:
                cur.execute("DELETE FROM chunks WHERE document_id = %s", (document_id,))
                conn.commit()

    pages = extract_pages(path)
    chunks = chunk_pages(pages)
    if not chunks:
        raise ValueError(f"No extractable text found in {path.name}")

    model = embedder or TextEmbedder()
    vectors = model.embed_passages([chunk.content for chunk in chunks])

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    stored_path = UPLOAD_DIR / f"{content_hash[:12]}_{path.name}"
    if path.resolve() != stored_path.resolve():
        shutil.copy2(path, stored_path)

    with get_connection() as conn:
        with conn.cursor() as cur:
            if document_id is None:
                cur.execute(
                    """
                    INSERT INTO documents (filename, content_hash, page_count)
                    VALUES (%s, %s, %s)
                    RETURNING id
                    """,
                    (path.name, content_hash, len(pages)),
                )
                document_id = cur.fetchone()[0]
            else:
                cur.execute(
                    """
                    UPDATE documents
                    SET filename = %s, page_count = %s
                    WHERE id = %s
                    """,
                    (path.name, len(pages), document_id),
                )
            for chunk, vector in zip(chunks, vectors, strict=True):
                cur.execute(
                    """
                    INSERT INTO chunks (
                      document_id, chunk_index, page_start, page_end, chapter, content, embedding, model
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        document_id,
                        chunk.chunk_index,
                        chunk.page_start,
                        chunk.page_end,
                        chunk.chapter,
                        chunk.content,
                        vector,
                        model.model_id,
                    ),
                )
        conn.commit()

    return {
        "status": "indexed",
        "document_id": document_id,
        "filename": path.name,
        "chunks": len(chunks),
        "pages": len(pages),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest a PDF into pgvector.")
    parser.add_argument("pdf", type=str, help="Path to a PDF file")
    parser.add_argument("--force", action="store_true", help="Re-index the PDF if it is already stored")
    args = parser.parse_args()

    print(f"Ingesting {args.pdf}...")
    print("Loading embedding model (first run downloads the weights)...")
    result = ingest_pdf(args.pdf, force=args.force)
    if result["status"] == "skipped":
        print(f"Already indexed: {result['filename']}")
        return
    print(
        f"Indexed {result['filename']}: {result['pages']} pages, {result['chunks']} chunks."
    )


if __name__ == "__main__":
    main()
