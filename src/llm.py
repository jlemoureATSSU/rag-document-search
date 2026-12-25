from __future__ import annotations

import os

import httpx

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "llama3.2:3b"
HISTORY_MESSAGE_LIMIT = 6


class LocalLLM:
    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        self.base_url = (base_url or os.environ.get("OLLAMA_URL") or DEFAULT_OLLAMA_URL).rstrip("/")
        self.model = model or os.environ.get("OLLAMA_MODEL") or DEFAULT_MODEL

    def is_available(self) -> bool:
        try:
            response = httpx.get(f"{self.base_url}/api/tags", timeout=2.0)
            response.raise_for_status()
            return True
        except httpx.HTTPError:
            return False

    def _chat(self, messages: list[dict], timeout: float = 120.0) -> str:
        response = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "messages": messages,
            },
            timeout=timeout,
        )
        response.raise_for_status()
        data = response.json()
        return (data.get("message") or {}).get("content", "").strip()

    def rewrite_query(self, question: str, history: list[dict]) -> str:
        recent = history[-HISTORY_MESSAGE_LIMIT:]
        if not recent:
            return question

        transcript = "\n".join(f"{item['role']}: {item['content']}" for item in recent)
        rewritten = self._chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Rewrite the latest user question as a standalone search query "
                        "for the uploaded documents. Resolve pronouns and references using the conversation. "
                        "Keep names, titles, and other distinctive terms from the conversation. "
                        "Return only the search query."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Conversation:\n{transcript}\n\nLatest question: {question}",
                },
            ],
            timeout=60.0,
        )
        query = rewritten.splitlines()[0].strip().strip('"')
        return query or question

    def answer(
        self,
        question: str,
        excerpts: list[dict],
        history: list[dict] | None = None,
    ) -> str:
        context_blocks = []
        for i, excerpt in enumerate(excerpts, start=1):
            location = []
            if excerpt.get("filename"):
                location.append(excerpt["filename"])
            if excerpt.get("chapter"):
                location.append(excerpt["chapter"])
            if excerpt.get("page_start"):
                if excerpt.get("page_end") and excerpt["page_end"] != excerpt["page_start"]:
                    location.append(f"pages {excerpt['page_start']}-{excerpt['page_end']}")
                else:
                    location.append(f"page {excerpt['page_start']}")
            header = f"Excerpt {i}"
            if location:
                header += f" ({', '.join(location)})"
            context_blocks.append(f"{header}:\n{excerpt['content']}")

        messages: list[dict] = [
            {
                "role": "system",
                "content": (
                    "You answer questions about the uploaded documents. "
                    "Use only the provided excerpts. Do not add facts from outside knowledge. "
                    "Use the recent conversation only to understand follow-up questions, then answer from the current excerpts. "
                    "If the question asks for a list, include every matching item found in the excerpts. "
                    "If the question is about a specific person, job, file, or section, use only the excerpts about that topic. "
                    "If the excerpts do not contain the answer, say that you cannot find it in the documents. "
                    "Mention filename, page, or chapter details when they help."
                ),
            }
        ]
        for item in (history or [])[-HISTORY_MESSAGE_LIMIT:]:
            messages.append({"role": item["role"], "content": item["content"]})

        messages.append(
            {
                "role": "user",
                "content": (
                    "Document excerpts:\n\n"
                    + "\n\n".join(context_blocks)
                    + f"\n\nQuestion: {question}"
                ),
            }
        )
        return self._chat(messages)
