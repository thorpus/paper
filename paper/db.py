"""SQLite storage layer for Paper."""

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


DB_PATH = Path.home() / ".paper" / "paper.db"
FILES_DIR = Path.home() / ".paper" / "files"


@dataclass
class Document:
    id: int | None
    filename: str
    file_path: str
    category: str
    subcategory: str
    date: str | None          # date on the document itself (e.g. receipt date)
    vendor: str | None        # who issued it: "Discount Tire", "Kaiser", etc.
    summary: str              # one-line human summary
    raw_text: str             # full extracted text
    tags: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())


def init_db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    FILES_DIR.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            filename    TEXT NOT NULL,
            file_path   TEXT NOT NULL,
            category    TEXT NOT NULL,
            subcategory TEXT NOT NULL,
            date        TEXT,
            vendor      TEXT,
            summary     TEXT NOT NULL,
            raw_text    TEXT NOT NULL,
            tags        TEXT NOT NULL DEFAULT '[]',
            metadata    TEXT NOT NULL DEFAULT '{}',
            created_at  TEXT NOT NULL
        )
    """)
    # Full-text search virtual table
    conn.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts
        USING fts5(
            summary,
            raw_text,
            vendor,
            category,
            subcategory,
            tags,
            content='documents',
            content_rowid='id'
        )
    """)
    # Keep FTS in sync via triggers
    conn.execute("""
        CREATE TRIGGER IF NOT EXISTS documents_ai AFTER INSERT ON documents BEGIN
            INSERT INTO documents_fts(rowid, summary, raw_text, vendor, category, subcategory, tags)
            VALUES (new.id, new.summary, new.raw_text, new.vendor, new.category, new.subcategory, new.tags);
        END
    """)
    conn.execute("""
        CREATE TRIGGER IF NOT EXISTS documents_ad AFTER DELETE ON documents BEGIN
            INSERT INTO documents_fts(documents_fts, rowid, summary, raw_text, vendor, category, subcategory, tags)
            VALUES ('delete', old.id, old.summary, old.raw_text, old.vendor, old.category, old.subcategory, old.tags);
        END
    """)
    conn.commit()
    return conn


def save_document(conn: sqlite3.Connection, doc: Document) -> int:
    cur = conn.execute(
        """
        INSERT INTO documents
            (filename, file_path, category, subcategory, date, vendor,
             summary, raw_text, tags, metadata, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            doc.filename,
            doc.file_path,
            doc.category,
            doc.subcategory,
            doc.date,
            doc.vendor,
            doc.summary,
            doc.raw_text,
            json.dumps(doc.tags),
            json.dumps(doc.metadata),
            doc.created_at,
        ),
    )
    conn.commit()
    return cur.lastrowid


def fts_search(conn: sqlite3.Connection, query: str, limit: int = 10) -> list[dict]:
    """Full-text search returning matching document rows."""
    rows = conn.execute(
        """
        SELECT d.*
        FROM documents d
        JOIN documents_fts fts ON fts.rowid = d.id
        WHERE documents_fts MATCH ?
        ORDER BY rank
        LIMIT ?
        """,
        (query, limit),
    ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_all(conn: sqlite3.Connection, limit: int = 100) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM documents ORDER BY created_at DESC LIMIT ?", (limit,)
    ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_by_id(conn: sqlite3.Connection, doc_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
    return _row_to_dict(row) if row else None


def delete_document(conn: sqlite3.Connection, doc_id: int) -> bool:
    cur = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
    conn.commit()
    return cur.rowcount > 0


def _row_to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["tags"] = json.loads(d["tags"])
    d["metadata"] = json.loads(d["metadata"])
    return d
