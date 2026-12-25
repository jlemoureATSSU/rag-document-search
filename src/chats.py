from __future__ import annotations

from psycopg.types.json import Json

from src.db import get_connection


def list_chats() -> list[dict]:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                  c.id,
                  c.document_id,
                  c.title,
                  d.filename,
                  c.updated_at,
                  count(m.id) AS message_count
                FROM chats c
                LEFT JOIN documents d ON d.id = c.document_id
                LEFT JOIN messages m ON m.chat_id = c.id
                GROUP BY c.id, d.filename
                ORDER BY c.updated_at DESC
                """
            )
            rows = cur.fetchall()
    return [
        {
            "id": row[0],
            "document_id": row[1],
            "title": row[2],
            "filename": row[3] or "All documents",
            "updated_at": row[4],
            "message_count": row[5],
        }
        for row in rows
    ]


def get_chat(chat_id: int) -> dict | None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT c.id, c.document_id, c.title, d.filename, d.page_count
                FROM chats c
                LEFT JOIN documents d ON d.id = c.document_id
                WHERE c.id = %s
                """,
                (chat_id,),
            )
            row = cur.fetchone()
    if row is None:
        return None
    return {
        "id": row[0],
        "document_id": row[1],
        "title": row[2],
        "filename": row[3] or "All documents",
        "page_count": row[4],
    }


def next_chat_title(document_id: int | None, base_title: str) -> str:
    with get_connection() as conn:
        with conn.cursor() as cur:
            if document_id is None:
                cur.execute("SELECT count(*) FROM chats WHERE document_id IS NULL")
            else:
                cur.execute(
                    "SELECT count(*) FROM chats WHERE document_id = %s",
                    (document_id,),
                )
            existing = int(cur.fetchone()[0])
    if existing == 0:
        return base_title
    return f"{base_title} ({existing + 1})"


def create_chat(document_id: int | None, title: str) -> dict:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO chats (document_id, title)
                VALUES (%s, %s)
                RETURNING id, document_id, title
                """,
                (document_id, title),
            )
            row = cur.fetchone()
        conn.commit()
    return {"id": row[0], "document_id": row[1], "title": row[2]}


def delete_chat(chat_id: int) -> None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM chats WHERE id = %s", (chat_id,))
        conn.commit()


def list_messages(chat_id: int) -> list[dict]:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, role, content, sources, created_at
                FROM messages
                WHERE chat_id = %s
                ORDER BY created_at, id
                """,
                (chat_id,),
            )
            rows = cur.fetchall()
    return [
        {
            "id": row[0],
            "role": row[1],
            "content": row[2],
            "sources": row[3] or [],
            "created_at": row[4],
        }
        for row in rows
    ]


def add_message(
    chat_id: int,
    role: str,
    content: str,
    sources: list[dict] | None = None,
) -> None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO messages (chat_id, role, content, sources)
                VALUES (%s, %s, %s, %s)
                """,
                (chat_id, role, content, Json(sources) if sources is not None else None),
            )
            cur.execute(
                "UPDATE chats SET updated_at = now() WHERE id = %s",
                (chat_id,),
            )
        conn.commit()
