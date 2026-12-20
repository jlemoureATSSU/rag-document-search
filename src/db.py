from __future__ import annotations

import os
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

DEFAULT_DATABASE_URL = "postgresql://rag:rag@localhost:5433/rag"
SCHEMA_PATH = Path(__file__).resolve().parent.parent / "db" / "init.sql"


def get_connection() -> psycopg.Connection:
    dsn = os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)
    conn = psycopg.connect(dsn)
    register_vector(conn)
    return conn


def ensure_schema() -> None:
    sql = SCHEMA_PATH.read_text()
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
        conn.commit()
