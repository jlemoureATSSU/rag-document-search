# rag-document-search

Local PDF chat for macOS. Upload documents, index their text, then ask questions in a chat tied to one PDF or across every indexed file. Follow-up questions keep recent conversation context. Embeddings, hybrid search, reranking, and answers all run on your machine.

Retrieval combines Postgres full-text search with pgvector embeddings, merges the two ranked lists, then reranks the top candidates with `BAAI/bge-reranker-base`.

## Requirements

- macOS with Apple Silicon
- [Homebrew](https://brew.sh)
- [OrbStack](https://orbstack.dev) or Docker Desktop
- `uv`
- [Ollama](https://ollama.com)

## Setup

```bash
brew install --cask orbstack
brew install uv ollama
open -a OrbStack

brew services start ollama
ollama pull llama3.2:3b

uv sync
docker compose up -d
```

Postgres runs on port `5433`.

## Run

```bash
uv run python -m streamlit run src/app.py --server.port 8503
```

Open the URL Streamlit prints. Then:

1. Start a chat by uploading a PDF, or by choosing **One document** or **All documents**. If you choose one document, pick which PDF to use.
2. Ask a question about that document, or across the full set of uploaded files.
3. Ask a follow-up, such as `What happened after that?`

A single-document chat searches only its own PDF. An all-documents chat can retrieve passages from any indexed file. Source passages appear under each answer.

The first ingest downloads `BAAI/bge-small-en-v1.5`. The first search or chat question downloads `BAAI/bge-reranker-base`.

## CLI

Index a PDF:

```bash
uv run python -m src.ingest path/to/story.pdf
```

Search chunks:

```bash
uv run python -m src.search "the locked garden gate" --document 1
```

Search defaults to hybrid retrieval. Use `--mode dense`, `--mode lexical`, or `--mode hybrid`. Omit `--document` to search every indexed PDF.

Ask one question:

```bash
uv run python -m src.ask "What did the narrator find in the second chapter?" --document 1
```

Re-index a file with `--force`.

## Retrieval eval

Eval is optional and is not part of chat. It measures retrieval only.

Keep a local `eval/questions.json` file. It's gitignored because questions will likely quote private documents. Then run:

```bash
uv run python -m src.eval
```

Example from a 32-question local set:

| mode | recall@5 | recall@10 |
|---|---|---|
| dense | 0.938 | 0.969 |
| lexical | 0.781 | 0.781 |
| hybrid | 0.969 | 0.969 |

Lexical recall is often lower on paraphrased questions, while hybrid retrieval adds exact names and terms that embeddings rank further down.

## Database

```bash
docker compose up -d
docker compose down
docker exec -it rag-document-db psql -U rag -d rag -c 'SELECT count(*) FROM chunks;'
```

Reset the database:

```bash
docker compose down -v && docker compose up -d
```

## Notes

- Ollama must be running before a chat can answer.
- Existing databases pick up the lexical index and all-documents chats the next time the app or ingest runs.
- Some PDFs look fine on screen but extract as garbled text. Ingest repairs those font maps automatically.
- Scanned PDFs with no text layer are not supported yet.
- A Hugging Face token warning on first model download can be ignored.
