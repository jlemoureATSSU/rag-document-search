from __future__ import annotations

import argparse

from src.chats import add_message, get_chat, list_messages
from src.embedder import TextEmbedder
from src.llm import LocalLLM
from src.reranker import ChunkReranker
from src.search import search_chunks


def _source_payload(excerpts: list[dict]) -> list[dict]:
    return [
        {
            "chunk_id": row["chunk_id"],
            "filename": row["filename"],
            "chunk_index": row["chunk_index"],
            "page_start": row["page_start"],
            "page_end": row["page_end"],
            "chapter": row["chapter"],
            "content": row["content"],
            "score": row["score"],
        }
        for row in excerpts
    ]


def ask_question(
    question: str,
    top_k: int = 5,
    document_id: int | None = None,
    history: list[dict] | None = None,
    embedder: TextEmbedder | None = None,
    reranker: ChunkReranker | None = None,
) -> dict:
    llm = LocalLLM()
    if not llm.is_available():
        raise RuntimeError(
            "Ollama is not running. Start it with `brew services start ollama`, "
            "then pull a model with `ollama pull llama3.2:3b`."
        )

    search_query = question
    if history:
        try:
            search_query = llm.rewrite_query(question, history)
        except Exception:
            recent_questions = [item["content"] for item in history if item["role"] == "user"][-2:]
            search_query = " ".join([*recent_questions, question])

    excerpts = search_chunks(
        search_query,
        top_k=top_k,
        document_id=document_id,
        embedder=embedder,
        reranker=reranker,
        mode="hybrid",
    )
    if not excerpts:
        return {
            "answer": "No matching passages were found in the uploaded documents.",
            "excerpts": [],
            "search_query": search_query,
        }

    answer = llm.answer(question, excerpts, history=history)
    return {"answer": answer, "excerpts": excerpts, "search_query": search_query}


def ask_in_chat(
    chat_id: int,
    question: str,
    top_k: int = 5,
    embedder: TextEmbedder | None = None,
    reranker: ChunkReranker | None = None,
) -> dict:
    chat = get_chat(chat_id)
    if chat is None:
        raise ValueError(f"Chat {chat_id} was not found.")

    history = list_messages(chat_id)
    result = ask_question(
        question,
        top_k=top_k,
        document_id=chat["document_id"],
        history=history,
        embedder=embedder,
        reranker=reranker,
    )
    add_message(chat_id, "user", question)
    add_message(chat_id, "assistant", result["answer"], sources=_source_payload(result["excerpts"]))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question about indexed PDFs.")
    parser.add_argument("question", type=str, help="Question to answer from the documents")
    parser.add_argument("--top", type=int, default=5, help="Number of chunks to retrieve")
    parser.add_argument("--document", type=int, default=None, help="Limit search to one document id")
    args = parser.parse_args()

    result = ask_question(args.question, top_k=args.top, document_id=args.document)
    print(result["answer"])
    if result["excerpts"]:
        print("\nSources:")
        for row in result["excerpts"]:
            location = row["filename"]
            if row["page_start"]:
                location += f" p.{row['page_start']}"
            print(f"  - {row['score']:.4f}  {location}")


if __name__ == "__main__":
    main()
