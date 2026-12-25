from __future__ import annotations

from pathlib import Path
import tempfile

import streamlit as st

from src.ask import ask_in_chat
from src.chats import create_chat, delete_chat, get_chat, list_chats, list_messages, next_chat_title
from src.db import ensure_schema, get_connection
from src.embedder import TextEmbedder
from src.ingest import ingest_pdf
from src.llm import LocalLLM
from src.reranker import ChunkReranker
from src.search import list_documents

st.set_page_config(page_title="Document Chats", layout="wide")


@st.cache_resource
def load_embedder() -> TextEmbedder:
    return TextEmbedder()


@st.cache_resource
def load_reranker() -> ChunkReranker:
    return ChunkReranker()


@st.cache_resource
def load_schema() -> bool:
    ensure_schema()
    return True


def db_ready() -> tuple[bool, str | None]:
    try:
        load_schema()
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
        return True, None
    except Exception as exc:
        return False, str(exc)


def source_label(row: dict) -> str:
    location = row.get("filename") or "Document"
    if row.get("chapter"):
        location += f" · {row['chapter']}"
    if row.get("page_start"):
        if row.get("page_end") and row["page_end"] != row["page_start"]:
            location += f" · pages {row['page_start']}-{row['page_end']}"
        else:
            location += f" · page {row['page_start']}"
    score = row.get("score", row.get("similarity"))
    if score is not None:
        return f"retrieval score {score:.4f} · {location}"
    return location


def start_chat_for_document(document_id: int, title: str) -> None:
    chat = create_chat(document_id, next_chat_title(document_id, title))
    st.session_state["chat_id"] = chat["id"]
    st.session_state["pending_question"] = None


def start_chat_for_all_documents() -> None:
    chat = create_chat(None, next_chat_title(None, "All documents"))
    st.session_state["chat_id"] = chat["id"]
    st.session_state["pending_question"] = None


st.title("Document Chats")
st.caption("Chat with one PDF, or search across every indexed document. Follow-up questions keep recent context.")

ready, db_error = db_ready()
llm = LocalLLM()
ollama_ready = llm.is_available()

if "chat_id" not in st.session_state:
    st.session_state["chat_id"] = None
if "uploader_key" not in st.session_state:
    st.session_state["uploader_key"] = 0
if "pending_question" not in st.session_state:
    st.session_state["pending_question"] = None

with st.sidebar:
    st.header("Chats")

    if not ready:
        st.error(f"Database error: {db_error}")
        st.info("Start Postgres with `docker compose up -d`.")
        documents = []
        chats = []
    else:
        documents = list_documents()
        chats = list_chats()

    if ollama_ready:
        st.success(f"Ollama ready · `{llm.model}`")
    else:
        st.warning("Ollama is not running. Start it before asking questions.")

    st.divider()
    st.subheader("New chat")
    uploaded = st.file_uploader(
        "Upload a PDF",
        type=["pdf"],
        key=f"pdf_uploader_{st.session_state['uploader_key']}",
    )
    if uploaded and st.button("Start chat from PDF", width="stretch"):
        st.session_state["pending_upload"] = uploaded

    if documents:
        chat_scope = st.radio(
            "Chat context",
            options=["One document", "All documents"],
            horizontal=True,
        )
        if chat_scope == "All documents":
            if st.button("Start chat", width="stretch"):
                start_chat_for_all_documents()
                st.rerun()
        else:
            document_labels = {
                f"{doc['filename']} · {doc['chunk_count']} chunks · #{doc['id']}": doc["id"]
                for doc in documents
            }
            selected_doc_label = st.selectbox(
                "Choose a document",
                options=list(document_labels.keys()),
            )
            if st.button("Start chat", width="stretch"):
                document_id = document_labels[selected_doc_label]
                filename = next(doc["filename"] for doc in documents if doc["id"] == document_id)
                start_chat_for_document(document_id, filename)
                st.rerun()

    st.divider()
    st.subheader("Previous chats")
    if not chats:
        st.caption("No chats yet.")
    for chat in chats:
        selected = chat["id"] == st.session_state["chat_id"]
        open_col, delete_col = st.columns([4, 1])
        with open_col:
            if st.button(
                chat["title"],
                key=f"chat_{chat['id']}",
                width="stretch",
                type="primary" if selected else "secondary",
            ):
                st.session_state["chat_id"] = chat["id"]
                st.session_state["pending_question"] = None
                st.rerun()
        with delete_col:
            if st.button(
                "",
                icon=":material/delete:",
                key=f"delete_chat_{chat['id']}",
                help="Delete chat",
                width="stretch",
            ):
                delete_chat(chat["id"])
                if st.session_state.get("chat_id") == chat["id"]:
                    st.session_state["chat_id"] = None
                    st.session_state["pending_question"] = None
                st.rerun()
        st.caption(f"{chat['filename']} · {chat['message_count']} messages")

    st.divider()
    top_k = st.slider("Retrieved chunks", min_value=1, max_value=12, value=5)

if st.session_state.get("pending_upload") is not None:
    upload = st.session_state.pop("pending_upload")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir) / upload.name
        tmp_path.write_bytes(upload.getbuffer())
        try:
            with st.spinner(f"Indexing {upload.name}..."):
                result = ingest_pdf(tmp_path, embedder=load_embedder())
            start_chat_for_document(result["document_id"], upload.name)
            st.session_state["uploader_key"] += 1
            st.rerun()
        except Exception as exc:
            st.error(f"Could not start chat: {exc}")

chat_id = st.session_state.get("chat_id")
chat = get_chat(chat_id) if ready and chat_id else None

if chat is None:
    st.info("Start a chat by uploading a PDF, or by choosing one document or all documents.")
    st.stop()

st.markdown(
    """
    <style>
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        flex-direction: row-reverse;
        width: fit-content;
        max-width: 80%;
        margin-left: auto;
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
        flex: 0 1 auto;
        width: auto;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.subheader(chat["title"])
if chat["document_id"] is None:
    st.caption("This chat searches every indexed PDF.")
else:
    st.caption(f"This chat uses only `{chat['filename']}`.")

messages = list_messages(chat["id"])
if not messages:
    if chat["document_id"] is None:
        st.write("Ask a question across all uploaded documents. Follow-ups can refer back to earlier answers.")
    else:
        st.write("Ask a question about this document. Follow-ups can refer back to earlier answers.")

for message in messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message["role"] == "assistant" and message["sources"]:
            with st.expander("Sources"):
                for row in message["sources"]:
                    st.markdown(f"**{source_label(row)}**")
                    st.write(row["content"])

pending_question = st.session_state.get("pending_question")
if pending_question:
    with st.chat_message("user"):
        st.write(pending_question)

prompt = st.chat_input(
    "Ask a question across all documents"
    if chat["document_id"] is None
    else "Ask a question about this document",
    disabled=bool(pending_question),
)
if prompt:
    if not ollama_ready:
        st.error("Ollama is not running, so the chat cannot generate an answer.")
    else:
        st.session_state["pending_question"] = prompt.strip()
        st.rerun()

if pending_question:
    with st.spinner("Reading the document and answering..."):
        try:
            ask_in_chat(
                chat["id"],
                pending_question,
                top_k=top_k,
                embedder=load_embedder(),
                reranker=load_reranker(),
            )
        except Exception as exc:
            st.session_state["pending_question"] = None
            st.error(f"Could not answer: {exc}")
        else:
            st.session_state["pending_question"] = None
            st.rerun()
