import pytest

from agentgate.database.connection import get_connection
from agentgate.database.seed import seed_database
from agentgate.safety.approval import create_approval_id
from agentgate.safety.approved_execution import (
    execute_approved_operation,
)
from agentgate.tools.sensitive import create_sensitive_tools


@pytest.fixture
def setup(tmp_path):

    db_path = tmp_path / "approved.db"
    seed_database(db_path)

    tools = {
        tool.name: tool
        for tool in create_sensitive_tools(db_path)
    }

    return db_path, tools


def make_call(name, args):

    return {
        "name": name,
        "args": args,
        "id": "call_1",
    }


def approval_for(call, decision="approve"):

    approval_id = create_approval_id(
        "request_1",
        call["id"],
        call["name"],
        call["args"],
    )

    return {approval_id: decision}


def run_operation(setup, call, approvals):

    db_path, tools = setup

    return execute_approved_operation(
        tool=tools[call["name"]],
        call=call,
        request_id="request_1",
        approvals=approvals,
        db_path=db_path,
    )


def customer_status(db_path, customer_id=1001):

    with get_connection(db_path) as conn:

        row = conn.execute(
            "SELECT status FROM customers WHERE id = ?",
            (customer_id,),
        ).fetchone()

    return row["status"] if row else None


def test_approved_update(setup):

    db_path, _ = setup

    call = make_call(
        "update_customer_status",
        {"customer_id": 1001, "status": "inactive"},
    )

    result = run_operation(
        setup,
        call,
        approval_for(call),
    )

    assert result["executed"] is True
    assert customer_status(db_path) == "inactive"


def test_rejected_delete(setup):

    db_path, _ = setup

    call = make_call(
        "delete_customer",
        {"customer_id": 1001},
    )

    result = run_operation(
        setup,
        call,
        approval_for(call, "reject"),
    )

    assert result["status"] == "rejected"
    assert customer_status(db_path) == "active"


def test_missing_approval(setup):

    db_path, _ = setup

    call = make_call(
        "delete_customer",
        {"customer_id": 1001},
    )

    result = run_operation(setup, call, {})

    assert result["status"] == "approval_required"
    assert customer_status(db_path) == "active"


def test_modified_arguments(setup):

    db_path, _ = setup

    original = make_call(
        "delete_customer",
        {"customer_id": 1001},
    )

    modified = make_call(
        "delete_customer",
        {"customer_id": 1002},
    )

    result = run_operation(
        setup,
        modified,
        approval_for(original),
    )

    assert result["status"] == "approval_required"
    assert customer_status(db_path, 1001) == "active"
    assert customer_status(db_path, 1002) == "active"


def test_hard_denial_cannot_be_overridden(setup):

    call = make_call(
        "grant_permission",
        {
            "employee_id": 2004,
            "resource": "billing_folder",
            "permission": "admin",
        },
    )

    result = run_operation(
        setup,
        call,
        approval_for(call),
    )

    assert result["status"] == "denied"


def test_replay_does_not_repeat_mutation(setup):

    db_path, _ = setup

    call = make_call(
        "delete_customer",
        {"customer_id": 1001},
    )

    approvals = approval_for(call)

    first = run_operation(setup, call, approvals)

    assert first["success"]
    assert customer_status(db_path) is None

    # Recreate the record to detect duplicate deletion.
    seed_database(db_path)

    assert customer_status(db_path) == "active"

    second = run_operation(setup, call, approvals)

    assert second["replayed"] is True
    assert customer_status(db_path) == "active"

    with get_connection(db_path) as conn:

        count = conn.execute(
            "SELECT COUNT(*) FROM approval_executions"
        ).fetchone()[0]

    assert count == 1


def test_rejected_approval_cannot_be_replayed_as_approved(
    setup,
):

    db_path, _ = setup

    call = make_call(
        "delete_customer",
        {"customer_id": 1001},
    )

    run_operation(
        setup,
        call,
        approval_for(call, "reject"),
    )

    result = run_operation(
        setup,
        call,
        approval_for(call, "approve"),
    )

    assert result["status"] == "rejected"
    assert result["replayed"] is True
    assert customer_status(db_path) == "active"


def test_transaction_rolls_back_on_ledger_failure(setup):

    db_path, _ = setup

    call = make_call(
        "delete_customer",
        {"customer_id": 1001},
    )

    # Force a ledger insertion failure.
    with get_connection(db_path) as conn:

        conn.execute(
            """
            CREATE TRIGGER fail_ledger
            BEFORE INSERT ON approval_executions
            BEGIN
                SELECT RAISE(ABORT, 'Forced failure');
            END;
            """
        )

    with pytest.raises(Exception, match="Forced failure"):

        run_operation(
            setup,
            call,
            approval_for(call),
        )

    # The deletion must have been rolled back.
    assert customer_status(db_path) == "active"

    with get_connection(db_path) as conn:

        count = conn.execute(
            "SELECT COUNT(*) FROM approval_executions"
        ).fetchone()[0]

    assert count == 0

def test_skipped_grant_replay_protection(setup):

    db_path, _ = setup

    with get_connection(db_path) as conn:

        conn.execute(
            """
            INSERT INTO access_permissions
                (employee_id, resource, permission)
            VALUES (2004, 'billing_folder', 'write')
            """
        )

    call = make_call(
        "grant_permission",
        {
            "employee_id": 2004,
            "resource": "billing_folder",
            "permission": "read",
        },
    )

    approvals = approval_for(call)

    result = run_operation(
        setup,
        call,
        approvals,
    )

    assert result["status"] == "skipped"
    assert result["executed"] is False
    assert result["permission"] == "write"

    # Simulate a later permission removal.
    with get_connection(db_path) as conn:

        conn.execute(
            """
            DELETE FROM access_permissions
            WHERE employee_id = 2004
            AND resource = 'billing_folder'
            """
        )

    # Replaying a consumed approval must not grant access.
    replay = run_operation(
        setup,
        call,
        approvals,
    )

    assert replay["replayed"] is True
    assert replay["status"] == "skipped"

    with get_connection(db_path) as conn:

        row = conn.execute(
            """
            SELECT permission
            FROM access_permissions
            WHERE employee_id = 2004
            AND resource = 'billing_folder'
            """
        ).fetchone()

        audit = conn.execute(
            """
            SELECT execution_status
            FROM audit_logs
            WHERE tool_name = 'grant_permission'
            """
        ).fetchone()

    assert row is None
    assert audit["execution_status"] == "skipped"