from __future__ import annotations

import argparse

from src.lexical import search_lexical

RRF_K = 60
FUSION_CANDIDATES = 20
CITATION_FIELDS = (
    "chunk_id",
    "document_id",
    "filename",
    "chunk_index",
    "page_start",
    "page_end",
    "chapter",
    "content",
)


def _citation_row(row: dict) -> dict:
    return {field: row.get(field) for field in CITATION_FIELDS}


def fuse_rrf(
    dense_results: list[dict],
    lexical_results: list[dict],
    top_k: int = FUSION_CANDIDATES,
    k: int = RRF_K,
) -> list[dict]:
    fused: dict[int, dict] = {}

    for rank, row in enumerate(dense_results, start=1):
        item = _citation_row(row)
        item["dense_rank"] = rank
        item["lexical_rank"] = None
        fused[row["chunk_id"]] = item

    for rank, row in enumerate(lexical_results, start=1):
        chunk_id = row["chunk_id"]
        item = fused.get(chunk_id)
        if item is None:
            item = _citation_row(row)
            item["dense_rank"] = None
            fused[chunk_id] = item
        item["lexical_rank"] = rank

    ranked = []
    for item in fused.values():
        score = 0.0
        if item["dense_rank"] is not None:
            score += 1.0 / (k + item["dense_rank"])
        if item["lexical_rank"] is not None:
            score += 1.0 / (k + item["lexical_rank"])
        item["rrf_score"] = score
        ranked.append(item)

    ranked.sort(key=lambda row: (-row["rrf_score"], row["chunk_id"]))
    return ranked[:top_k]


def _rank_label(rank: int | None) -> str:
    return "-" if rank is None else str(rank)


def _print_rows(title: str, rows: list[dict], score_key: str) -> None:
    print(f"\n{title}")
    if not rows:
        print("  (none)")
        return
    for rank, row in enumerate(rows, start=1):
        location = row["filename"]
        if row.get("chapter"):
            location += f" · {row['chapter']}"
        if row.get("page_start"):
            location += f" · p.{row['page_start']}"
        extra = ""
        if "dense_rank" in row or "lexical_rank" in row:
            extra = f"  dense={_rank_label(row.get('dense_rank'))} lexical={_rank_label(row.get('lexical_rank'))}"
        print(f"  {rank}. {row[score_key]:.4f}  chunk {row['chunk_id']}  {location}{extra}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fuse dense and lexical chunk rankings.")
    parser.add_argument("query", type=str, help="Search query")
    parser.add_argument("--top", type=int, default=FUSION_CANDIDATES, help="Candidates to retrieve from each search")
    parser.add_argument("--document", type=int, default=None, help="Limit search to one document id")
    args = parser.parse_args()

    from src.search import search_dense

    dense_results = search_dense(args.query, top_k=args.top, document_id=args.document)
    lexical_results = search_lexical(args.query, top_k=args.top, document_id=args.document)
    fused_results = fuse_rrf(dense_results, lexical_results, top_k=args.top)

    print(f'\nFusion query: "{args.query}"')
    _print_rows("Dense", dense_results, "similarity")
    _print_rows("Lexical", lexical_results, "lexical_score")
    _print_rows("Fused", fused_results, "rrf_score")


if __name__ == "__main__":
    main()
