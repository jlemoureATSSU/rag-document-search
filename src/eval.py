from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.embedder import TextEmbedder
from src.reranker import ChunkReranker
from src.search import list_documents, search_chunks

QUESTIONS_PATH = Path(__file__).resolve().parent.parent / "eval" / "questions.json"
EVAL_KS = (5, 10)
EVAL_MODES = ("dense", "lexical", "hybrid")


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    return json.loads(path.read_text())


def document_ids_by_filename() -> dict[str, int]:
    return {doc["filename"]: doc["id"] for doc in list_documents()}


def chunk_matches(row: dict, question: dict) -> bool:
    if row.get("filename") != question["filename"]:
        return False

    snippet = question.get("snippet")
    if snippet:
        return snippet.lower() in (row.get("content") or "").lower()

    page = question.get("page_start")
    if page is None:
        return False
    start = row.get("page_start")
    end = row.get("page_end") or start
    return start is not None and start <= page <= end


def hit_at_k(results: list[dict], question: dict, k: int) -> bool:
    return any(chunk_matches(row, question) for row in results[:k])


def evaluate_mode(
    questions: list[dict],
    mode: str,
    embedder: TextEmbedder,
    reranker: ChunkReranker | None,
    filename_to_id: dict[str, int],
    retrieve_k: int,
) -> dict[int, set[str]]:
    hits = {k: set() for k in EVAL_KS}
    for question in questions:
        document_name = question.get("document")
        document_id = None
        if document_name:
            if document_name not in filename_to_id:
                raise FileNotFoundError(f"Indexed document not found: {document_name}")
            document_id = filename_to_id[document_name]

        results = search_chunks(
            question["question"],
            top_k=retrieve_k,
            document_id=document_id,
            embedder=embedder,
            reranker=reranker,
            mode=mode,
        )
        question_id = question.get("id") or question["question"]
        for k in EVAL_KS:
            if hit_at_k(results, question, k):
                hits[k].add(question_id)

    return hits


def recall_scores(hits: dict[int, set[str]], question_count: int) -> dict[int, float]:
    return {k: len(hits[k]) / question_count for k in EVAL_KS}


def print_table(scores: dict[str, dict[int, float]], question_count: int) -> None:
    print(f"\nRetrieval eval · {question_count} questions\n")
    print(f"{'mode':<10} {'recall@5':>10} {'recall@10':>10}")
    for mode in EVAL_MODES:
        print(f"{mode:<10} {scores[mode][5]:>10.3f} {scores[mode][10]:>10.3f}")


def print_k5_differences(hits: dict[str, dict[int, set[str]]]) -> None:
    dense = hits["dense"][5]
    lexical = hits["lexical"][5]
    hybrid = hits["hybrid"][5]
    print("\nRecall@5 differences")
    print(f"lexical only: {', '.join(sorted(lexical - dense)) or 'none'}")
    print(f"dense only: {', '.join(sorted(dense - lexical)) or 'none'}")
    print(f"hybrid recovers from dense: {', '.join(sorted(hybrid - dense)) or 'none'}")
    print(f"hybrid drops from dense: {', '.join(sorted(dense - hybrid)) or 'none'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare dense, lexical, and hybrid retrieval recall.")
    parser.add_argument(
        "--questions",
        type=Path,
        default=QUESTIONS_PATH,
        help="Path to the eval questions JSON file",
    )
    args = parser.parse_args()

    questions = load_questions(args.questions)
    if not questions:
        raise ValueError(f"No eval questions found in {args.questions}")

    filename_to_id = document_ids_by_filename()
    embedder = TextEmbedder()
    reranker = ChunkReranker()
    retrieve_k = max(EVAL_KS)

    hits = {
        mode: evaluate_mode(
            questions,
            mode=mode,
            embedder=embedder,
            reranker=reranker if mode == "hybrid" else None,
            filename_to_id=filename_to_id,
            retrieve_k=retrieve_k,
        )
        for mode in EVAL_MODES
    }
    scores = {mode: recall_scores(hits[mode], len(questions)) for mode in EVAL_MODES}
    print_table(scores, len(questions))
    print_k5_differences(hits)


if __name__ == "__main__":
    main()
