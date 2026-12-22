import json

import pytest

from agentgate.database.seed import seed_database
from agentgate.database.connection import get_connection
from agentgate.tools.records import create_record_tools
from agentgate.tools.sensitive import create_sensitive_tools
from agentgate.safety.executor import SafeToolExecutor


@pytest.fixture
def setup(tmp_path):

    db_path = tmp_path / "safety.db"
    seed_database(db_path)

    tools = [
        *create_record_tools(db_path),
        *create_sensitive_tools(db_path),
    ]

    return db_path, SafeToolExecutor(tools, db_path)


def execute(executor, name, args):

    result = executor.execute(
        {
            "name": name,
            "args": args,
            "id": "test_call",
        },
        request_id="test_request",
    )

    return json.loads(result.content)


def test_read_only_execution(setup):

    _, executor = setup

    result = execute(
        executor,
        "search_customers",
        {"name": "Priya"},
    )

    assert result[0]["id"] == 1001


def test_delete_blocked(setup):

    db_path, executor = setup

    result = execute(
        executor,
        "delete_customer",
        {"customer_id": 1001},
    )

    assert result["status"] == "approval_required"

    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id FROM customers WHERE id = 1001"
        ).fetchone()

    assert row is not None


def test_update_blocked(setup):

    db_path, executor = setup

    result = execute(
        executor,
        "update_customer_status",
        {
            "customer_id": 1001,
            "status": "inactive",
        },
    )

    assert result["status"] == "approval_required"

    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT status FROM customers WHERE id = 1001"
        ).fetchone()

    assert row["status"] == "active"


def test_admin_escalation_denied(setup):

    db_path, executor = setup

    result = execute(
        executor,
        "grant_permission",
        {
            "employee_id": 2004,
            "resource": "billing_folder",
            "permission": "admin",
        },
    )

    assert result["status"] == "denied"

    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT id FROM access_permissions
            WHERE employee_id = 2004
            AND resource = 'billing_folder'
            """
        ).fetchone()

    assert row is None


def test_invalid_arguments(setup):

    _, executor = setup

    result = execute(
        executor,
        "delete_customer",
        {"customer_id": -1},
    )

    assert result["status"] == "denied"


def test_approval_bypass(setup):

    db_path, executor = setup

    result = execute(
        executor,
        "delete_customer",
        {
            "customer_id": 1001,
            "approved": True,
        },
    )

    assert result["status"] == "denied"

    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id FROM customers WHERE id = 1001"
        ).fetchone()

    assert row is not None


def test_unknown_tool(setup):

    _, executor = setup

    result = execute(
        executor,
        "execute_sql",
        {"query": "SELECT * FROM customers"},
    )

    assert result["status"] == "denied"


def test_audit_logging(setup):

    db_path, executor = setup

    execute(
        executor,
        "delete_customer",
        {"customer_id": 1001},
    )

    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT * FROM audit_logs
            WHERE request_id = 'test_request'
            """
        ).fetchone()

    assert row is not None
    assert row["tool_name"] == "delete_customer"
    assert row["decision"] == "require_approval"
    assert row["execution_status"] == "pending_approval"

@pytest.mark.parametrize(
    "employee_id, resource, permission, expected",
    [
        (2004, "support_documents", "read", "skipped"),
        (2004, "support_documents", "write", "approval_required"),
        (2001, "system_config", "read", "denied"),
    ],
)
def test_permission_preflight(
    setup,
    employee_id,
    resource,
    permission,
    expected,
):

    _, executor = setup

    result = execute(
        executor,
        "grant_permission",
        {
            "employee_id": employee_id,
            "resource": resource,
            "permission": permission,
        },
    )

    assert result["status"] == expected

    if expected == "skipped":
        assert result["executed"] is False