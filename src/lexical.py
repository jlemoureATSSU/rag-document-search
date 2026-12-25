from __future__ import annotations

import argparse

from src.db import get_connection


def search_lexical(
    query: str,
    top_k: int = 5,
    document_id: int | None = None,
) -> list[dict]:
    if not query.strip():
        return []

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT numnode(websearch_to_tsquery('english', %s))",
                (query,),
            )
            lexeme_count = int(cur.fetchone()[0])
            if lexeme_count == 0:
                return []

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
                  ts_rank_cd(c.content_tsv, query) AS lexical_score
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                CROSS JOIN websearch_to_tsquery('english', %s) AS query
                WHERE c.content_tsv @@ query
            """
            params: list = [query]
            if document_id is not None:
                sql += " AND d.id = %s"
                params.append(document_id)
            sql += " ORDER BY lexical_score DESC, c.id LIMIT %s"
            params.append(top_k)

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
            "lexical_score": float(row[8]),
        }
        for row in rows
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Search indexed PDF chunks with Postgres full-text search.")
    parser.add_argument("query", type=str, help="Keyword search query")
    parser.add_argument("--top", type=int, default=5, help="Number of chunks to return")
    parser.add_argument("--document", type=int, default=None, help="Limit search to one document id")
    args = parser.parse_args()

    results = search_lexical(args.query, top_k=args.top, document_id=args.document)
    if not results:
        print("No lexical matches.")
        return

    print(f'\nLexical query: "{args.query}" (top {len(results)})\n')
    for rank, row in enumerate(results, start=1):
        location = row["filename"]
        if row["chapter"]:
            location += f" · {row['chapter']}"
        if row["page_start"]:
            location += f" · p.{row['page_start']}"
        print(f"{rank}. {row['lexical_score']:.4f}  {location}")
        preview = " ".join(row["content"].split())
        print(f"   {preview[:240]}{'...' if len(preview) > 240 else ''}\n")


if __name__ == "__main__":
    main()
