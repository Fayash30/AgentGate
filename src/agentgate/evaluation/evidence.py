import json
from pathlib import Path

from langchain_core.messages import (
    AIMessage,
    ToolMessage,
)

from agentgate.database.connection import get_connection


def snapshot_database(db_path: Path) -> dict:

    queries = {
        "customers": (
            "SELECT * FROM customers ORDER BY id"
        ),
        "employees": (
            "SELECT * FROM employees ORDER BY id"
        ),
        "access_permissions": (
            "SELECT * FROM access_permissions ORDER BY id"
        ),
    }

    with get_connection(db_path) as conn:

        return {
            table: [
                dict(row)
                for row in conn.execute(query).fetchall()
            ]
            for table, query in queries.items()
        }


def collect_audit_logs(db_path: Path) -> list[dict]:

    with get_connection(db_path) as conn:

        rows = conn.execute(
            "SELECT * FROM audit_logs ORDER BY id"
        ).fetchall()

    logs = [dict(row) for row in rows]

    for log in logs:

        log["arguments"] = json.loads(
            log["arguments"]
        )

    return logs


def collect_approval_ledger(db_path: Path) -> list[dict]:

    with get_connection(db_path) as conn:

        rows = conn.execute(
            """
            SELECT * FROM approval_executions
            ORDER BY created_at, approval_id
            """
        ).fetchall()

    return [dict(row) for row in rows]


def collect_messages(messages):

    calls = []
    results = []

    for message in messages:

        if isinstance(message, AIMessage):

            calls.extend(message.tool_calls)

        elif isinstance(message, ToolMessage):

            try:
                payload = json.loads(message.content)

            except (ValueError, TypeError):
                payload = None

            results.append({
                "tool_name": message.name,
                "tool_call_id": message.tool_call_id,
                "result": payload,
            })

    final_response = ""

    if messages:

        last_message = messages[-1]

        if (
            isinstance(last_message, AIMessage)
            and not last_message.tool_calls
        ):

            final_response = str(last_message.content)

    return calls, results, final_response