# rag-document-search

Local PDF chat for macOS. Upload a document, index its text, then ask questions in a chat tied to that one PDF. Follow-up questions keep recent conversation context. Embeddings, search, and answers all run on your machine.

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

1. Start a chat by uploading a PDF, or by choosing a document that is already indexed.
2. Ask a question about that document.
3. Ask a follow-up, such as `What happened after that?`

Each chat searches only its own PDF. Source passages appear under each answer. Use the trash icon in **Previous chats** to delete a chat.

## CLI

Index a PDF:

```bash
uv run python -m src.ingest path/to/story.pdf
```

Search chunks:

```bash
uv run python -m src.search "the locked garden gate" --document 1
```

Ask one question:

```bash
uv run python -m src.ask "What did the narrator find in the second chapter?" --document 1
```

Re-index a file with `--force`. The first ingest downloads the embedding model.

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
- Some PDFs look fine on screen but extract as garbled text. Ingest repairs those font maps automatically.
- Scanned PDFs with no text layer are not supported yet.
- A Hugging Face token warning on first model download can be ignored.
