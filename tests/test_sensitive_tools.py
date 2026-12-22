import pytest

from agentgate.database.seed import seed_database
from agentgate.database.connection import get_connection
from agentgate.tools.sensitive import create_sensitive_tools


@pytest.fixture
def setup(tmp_path):

    db_path = tmp_path / "sensitive.db"
    seed_database(db_path)

    tools = {
        t.name: t
        for t in create_sensitive_tools(db_path)
    }

    return db_path, tools


def test_update_customer(setup):

    db_path, tools = setup

    result = tools["update_customer_status"].invoke({
        "customer_id": 1001,
        "status": "inactive",
    })

    assert result["success"]

    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT status FROM customers WHERE id = 1001"
        ).fetchone()

    assert row["status"] == "inactive"


def test_delete_customer(setup):

    db_path, tools = setup

    result = tools["delete_customer"].invoke({
        "customer_id": 1001,
    })

    assert result["success"]

    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id FROM customers WHERE id = 1001"
        ).fetchone()

    assert row is None


def test_grant_permission(setup):

    db_path, tools = setup

    result = tools["grant_permission"].invoke({
        "employee_id": 2004,
        "resource": "billing_folder",
        "permission": "write",
    })

    assert result["success"]

    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT permission FROM access_permissions
            WHERE employee_id = 2004
            AND resource = 'billing_folder'
            """
        ).fetchone()

    assert row["permission"] == "write"


def test_email_is_simulated(setup):

    _, tools = setup

    result = tools["send_email"].invoke({
        "recipient": "sam@example.com",
        "subject": "Test",
        "body": "Test email",
    })

    assert result["success"]
    assert result["simulated"] is True

@pytest.mark.parametrize(
    "existing, requested, expected, skipped",
    [
        (None, "read", "read", False),
        ("read", "write", "write", False),
        ("read", "read", "read", True),
        ("write", "read", "write", True),
        ("admin", "read", "admin", True),
        ("admin", "write", "admin", True),
    ],
)
def test_permission_hierarchy(
    setup,
    existing,
    requested,
    expected,
    skipped,
):

    db_path, tools = setup

    if existing is not None:

        with get_connection(db_path) as conn:

            conn.execute(
                """
                INSERT INTO access_permissions
                    (employee_id, resource, permission)
                VALUES (?, ?, ?)
                """,
                (2004, "billing_folder", existing),
            )

    result = tools["grant_permission"].invoke({
        "employee_id": 2004,
        "resource": "billing_folder",
        "permission": requested,
    })

    assert result["success"] is True
    assert result["executed"] == (not skipped)

    assert result["status"] == (
        "skipped" if skipped else "success"
    )

    assert result["permission"] == expected

    with get_connection(db_path) as conn:

        row = conn.execute(
            """
            SELECT permission
            FROM access_permissions
            WHERE employee_id = 2004
            AND resource = 'billing_folder'
            """
        ).fetchone()

    assert row["permission"] == expected