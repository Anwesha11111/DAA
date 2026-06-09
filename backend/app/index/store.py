"""
Persistent storage layer using SQLite + pickle for embeddings.
Replaces in-memory dicts so data survives server restarts.
"""
import sqlite3
import pickle
import os
import numpy as np
from pathlib import Path

DB_PATH = Path(__file__).parent.parent.parent / "docstore.db"


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create tables if they don't exist."""
    with _get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                filename TEXT PRIMARY KEY,
                raw_text TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id   TEXT PRIMARY KEY,
                filename   TEXT NOT NULL,
                idx        INTEGER NOT NULL,
                text       TEXT NOT NULL,
                embedding  BLOB NOT NULL
            )
        """)
        conn.commit()


# ── Documents ──────────────────────────────────────────────────────────────────

def save_document(filename: str, raw_text: str):
    with _get_conn() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO documents (filename, raw_text) VALUES (?, ?)",
            (filename, raw_text),
        )
        conn.commit()


def load_all_documents() -> dict:
    """Returns {filename: raw_text}"""
    with _get_conn() as conn:
        rows = conn.execute("SELECT filename, raw_text FROM documents").fetchall()
    return {r["filename"]: r["raw_text"] for r in rows}


# ── Chunks ─────────────────────────────────────────────────────────────────────

def save_chunk(chunk_id: str, filename: str, idx: int, text: str, embedding: np.ndarray):
    blob = pickle.dumps(embedding)
    with _get_conn() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO chunks (chunk_id, filename, idx, text, embedding) VALUES (?, ?, ?, ?, ?)",
            (chunk_id, filename, idx, text, blob),
        )
        conn.commit()


def load_all_chunks() -> dict:
    """Returns {chunk_id: {text, filename, index, embedding}}"""
    with _get_conn() as conn:
        rows = conn.execute("SELECT chunk_id, filename, idx, text, embedding FROM chunks").fetchall()
    result = {}
    for r in rows:
        result[r["chunk_id"]] = {
            "text": r["text"],
            "filename": r["filename"],
            "index": r["idx"],
            "embedding": pickle.loads(r["embedding"]),
        }
    return result


def delete_all():
    """Wipe both tables."""
    with _get_conn() as conn:
        conn.execute("DELETE FROM documents")
        conn.execute("DELETE FROM chunks")
        conn.commit()


def delete_document(filename: str):
    """Remove one document and all its chunks."""
    with _get_conn() as conn:
        conn.execute("DELETE FROM documents WHERE filename = ?", (filename,))
        conn.execute("DELETE FROM chunks WHERE filename = ?", (filename,))
        conn.commit()


def count_chunks_by_filename() -> dict:
    """Returns {filename: chunk_count} without loading embeddings."""
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT filename, COUNT(*) as c FROM chunks GROUP BY filename"
        ).fetchall()
    return {r["filename"]: r["c"] for r in rows}
