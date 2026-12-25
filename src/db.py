from __future__ import annotations

import os
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

DEFAULT_DATABASE_URL = "postgresql://rag:rag@localhost:5433/rag"
DB_DIR = Path(__file__).resolve().parent.parent / "db"
SCHEMA_PATH = DB_DIR / "init.sql"
MIGRATE_V2_PATH = DB_DIR / "migrate_v2.sql"
MIGRATE_V3_NULLABLE_CHAT_DOCUMENT_PATH = DB_DIR / "migrate_v3_nullable_chat_document.sql"


def get_connection() -> psycopg.Connection:
    dsn = os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)
    conn = psycopg.connect(dsn)
    register_vector(conn)
    return conn


def ensure_schema() -> None:
    statements = [
        SCHEMA_PATH.read_text(),
        MIGRATE_V2_PATH.read_text(),
        MIGRATE_V3_NULLABLE_CHAT_DOCUMENT_PATH.read_text(),
    ]
    with get_connection() as conn:
        with conn.cursor() as cur:
            for sql in statements:
                cur.execute(sql)
        conn.commit()
