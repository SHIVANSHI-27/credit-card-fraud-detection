"""SQLite connection management with explicit error handling and transaction safety."""

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Iterator, Optional

from pipeline.config import DB_PATH


class DatabaseError(Exception):
    """Domain exception wrapping SQLite operational or integrity failures."""


@contextmanager
def get_connection(db_path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    """Yield a transactional SQLite connection with foreign keys enabled."""
    target = Path(db_path) if db_path is not None else DB_PATH
    is_memory = str(target) == ":memory:"
    if not is_memory:
        target.parent.mkdir(parents=True, exist_ok=True)

    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(str(target), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        if not is_memory:
            conn.execute("PRAGMA journal_mode = WAL;")
        yield conn
        conn.commit()
    except sqlite3.Error as exc:
        if conn is not None:
            conn.rollback()
        raise DatabaseError(f"SQLite error ({type(exc).__name__}): {exc}") from exc
    finally:
        if conn is not None:
            conn.close()
