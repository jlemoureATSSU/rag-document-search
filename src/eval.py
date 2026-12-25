from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.embedder import TextEmbedder
from src.reranker import ChunkReranker
from src.search import list_documents, search_chunks

QUESTIONS_PATH = Path(__file__).resolve().parent.parent / "eval" / "questions.json"
EVAL_KS = (5, 10)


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
) -> dict[int, float]:
    hits = {k: 0 for k in EVAL_KS}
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
        for k in EVAL_KS:
            if hit_at_k(results, question, k):
                hits[k] += 1

    total = len(questions)
    return {k: hits[k] / total for k in EVAL_KS}


def print_table(scores: dict[str, dict[int, float]], question_count: int) -> None:
    print(f"\nRetrieval eval · {question_count} questions\n")
    print(f"{'mode':<10} {'recall@5':>10} {'recall@10':>10}")
    for mode in ("dense", "hybrid"):
        print(
            f"{mode:<10} {scores[mode][5]:>10.3f} {scores[mode][10]:>10.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare dense and hybrid retrieval recall.")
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

    scores = {
        "dense": evaluate_mode(
            questions,
            mode="dense",
            embedder=embedder,
            reranker=None,
            filename_to_id=filename_to_id,
            retrieve_k=retrieve_k,
        ),
        "hybrid": evaluate_mode(
            questions,
            mode="hybrid",
            embedder=embedder,
            reranker=reranker,
            filename_to_id=filename_to_id,
            retrieve_k=retrieve_k,
        ),
    }
    print_table(scores, len(questions))


if __name__ == "__main__":
    main()
