import sqlite3
from contextlib import contextmanager
from pathlib import Path
from collections.abc import Iterator

from agentgate.config import settings


@contextmanager
def get_connection(
    db_path: Path | None = None,
) -> Iterator[sqlite3.Connection]:

    path = db_path or settings.resolved_database_path
    path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(path, timeout=10)

    try:
        connection.row_factory = sqlite3.Row

        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")

        yield connection

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()
        