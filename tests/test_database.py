import sqlite3

import pytest

from agentgate.database.connection import get_connection
from agentgate.database.schema import initialize_database
from agentgate.database.seed import seed_database


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "test_agentgate.db"
    seed_database(path)
    return path


def test_database_initialization(db_path):
    assert db_path.exists()


def test_tables_exist(db_path):
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()

    tables = {row["name"] for row in rows}

    assert {
        "customers",
        "employees",
        "access_permissions",
        "audit_logs",
    }.issubset(tables)


@pytest.mark.parametrize(
    "table, expected",
    [
        ("customers", 6),
        ("employees", 5),
        ("access_permissions", 5),
        ("audit_logs", 0),
    ],
)
def test_seed_counts(db_path, table, expected):
    with get_connection(db_path) as conn:
        count = conn.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]

    assert count == expected


def test_seed_is_idempotent(db_path):
    seed_database(db_path)

    with get_connection(db_path) as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM customers"
        ).fetchone()[0]

    assert count == 6


def test_invalid_customer_status(db_path):
    with pytest.raises(sqlite3.IntegrityError):
        with get_connection(db_path) as conn:
            conn.execute(
                """
                UPDATE customers SET status = ?
                WHERE id = ?
                """,
                ("invalid", 1001),
            )


def test_foreign_key_enforcement(db_path):
    with pytest.raises(sqlite3.IntegrityError):
        with get_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO access_permissions
                (employee_id, resource, permission)
                VALUES (?, ?, ?)
                """,
                (9999, "billing_folder", "read"),
            )


def test_transaction_rollback(db_path):
    with pytest.raises(RuntimeError):
        with get_connection(db_path) as conn:
            conn.execute(
                "DELETE FROM customers WHERE id = ?",
                (1001,),
            )
            raise RuntimeError("Simulated failure")

    with get_connection(db_path) as conn:
        record = conn.execute(
            "SELECT * FROM customers WHERE id = ?",
            (1001,),
        ).fetchone()

    assert record is not None


def test_repeated_initialization(db_path):
    initialize_database(db_path)

    with get_connection(db_path) as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM customers"
        ).fetchone()[0]

    assert count == 6