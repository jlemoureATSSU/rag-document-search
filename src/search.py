from __future__ import annotations

import argparse

from src.db import get_connection
from src.embedder import TextEmbedder


def search_chunks(
    query: str,
    top_k: int = 5,
    document_id: int | None = None,
    embedder: TextEmbedder | None = None,
) -> list[dict]:
    model = embedder or TextEmbedder()
    query_vec = model.embed_query(query)

    sql = """
        SELECT
          c.id,
          d.id,
          d.filename,
          c.chunk_index,
          c.page_start,
          c.page_end,
          c.chapter,
          c.content,
          1 - (c.embedding <=> %s) AS similarity
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
    """
    params: list = [query_vec]
    if document_id is not None:
        sql += " WHERE d.id = %s"
        params.append(document_id)
    sql += " ORDER BY c.embedding <=> %s LIMIT %s"
    params.extend([query_vec, top_k])

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

    return [
        {
            "chunk_id": row[0],
            "document_id": row[1],
            "filename": row[2],
            "chunk_index": row[3],
            "page_start": row[4],
            "page_end": row[5],
            "chapter": row[6],
            "content": row[7],
            "similarity": float(row[8]),
        }
        for row in rows
    ]


def list_documents() -> list[dict]:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT d.id, d.filename, d.page_count, count(c.id) AS chunk_count, d.created_at
                FROM documents d
                LEFT JOIN chunks c ON c.document_id = d.id
                GROUP BY d.id
                ORDER BY d.created_at DESC
                """
            )
            rows = cur.fetchall()
    return [
        {
            "id": row[0],
            "filename": row[1],
            "page_count": row[2],
            "chunk_count": row[3],
            "created_at": row[4],
        }
        for row in rows
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Search indexed PDF chunks.")
    parser.add_argument("query", type=str, help="Natural language search query")
    parser.add_argument("--top", type=int, default=5, help="Number of chunks to return")
    parser.add_argument("--document", type=int, default=None, help="Limit search to one document id")
    args = parser.parse_args()

    results = search_chunks(args.query, top_k=args.top, document_id=args.document)
    if not results:
        print("No chunks indexed yet. Run: uv run python -m src.ingest path/to/file.pdf")
        return

    print(f'\nQuery: "{args.query}" (top {len(results)})\n')
    for rank, row in enumerate(results, start=1):
        location = row["filename"]
        if row["chapter"]:
            location += f" · {row['chapter']}"
        if row["page_start"]:
            location += f" · p.{row['page_start']}"
        print(f"{rank}. {row['similarity']:.4f}  {location}")
        preview = " ".join(row["content"].split())
        print(f"   {preview[:240]}{'...' if len(preview) > 240 else ''}\n")


if __name__ == "__main__":
    main()
