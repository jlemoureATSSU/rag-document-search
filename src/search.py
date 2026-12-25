from __future__ import annotations

import argparse

from src.db import get_connection
from src.embedder import TextEmbedder
from src.fusion import FUSION_CANDIDATES, fuse_rrf
from src.lexical import search_lexical
from src.reranker import ChunkReranker

SEARCH_MODES = ("dense", "lexical", "hybrid")


def search_dense(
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
            "score": float(row[8]),
        }
        for row in rows
    ]


def _with_compat_score(row: dict, score: float) -> dict:
    result = dict(row)
    result["score"] = float(score)
    result["similarity"] = float(score)
    return result


def search_chunks(
    query: str,
    top_k: int = 5,
    document_id: int | None = None,
    embedder: TextEmbedder | None = None,
    reranker: ChunkReranker | None = None,
    mode: str = "hybrid",
) -> list[dict]:
    if mode not in SEARCH_MODES:
        raise ValueError(f"Unknown search mode: {mode}")

    if mode == "dense":
        return search_dense(
            query,
            top_k=top_k,
            document_id=document_id,
            embedder=embedder,
        )

    if mode == "lexical":
        return [
            _with_compat_score(row, row["lexical_score"])
            for row in search_lexical(query, top_k=top_k, document_id=document_id)
        ]

    candidate_k = max(FUSION_CANDIDATES, top_k)
    dense_results = search_dense(
        query,
        top_k=candidate_k,
        document_id=document_id,
        embedder=embedder,
    )
    lexical_results = search_lexical(
        query,
        top_k=candidate_k,
        document_id=document_id,
    )
    fused_results = fuse_rrf(dense_results, lexical_results, top_k=candidate_k)
    model = reranker or ChunkReranker()
    reranked_results = model.rerank(query, fused_results, top_k=top_k)
    return [
        _with_compat_score(row, row["rerank_score"])
        for row in reranked_results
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
    parser.add_argument(
        "--mode",
        choices=SEARCH_MODES,
        default="hybrid",
        help="Retrieval mode: dense, lexical, or hybrid",
    )
    args = parser.parse_args()

    results = search_chunks(
        args.query,
        top_k=args.top,
        document_id=args.document,
        mode=args.mode,
    )
    if not results:
        print("No chunks indexed yet. Run: uv run python -m src.ingest path/to/file.pdf")
        return

    print(f'\nQuery: "{args.query}" ({args.mode}, top {len(results)})\n')
    for rank, row in enumerate(results, start=1):
        location = row["filename"]
        if row["chapter"]:
            location += f" · {row['chapter']}"
        if row["page_start"]:
            location += f" · p.{row['page_start']}"
        print(f"{rank}. {row['score']:.4f}  {location}")
        preview = " ".join(row["content"].split())
        print(f"   {preview[:240]}{'...' if len(preview) > 240 else ''}\n")


if __name__ == "__main__":
    main()
