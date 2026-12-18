import json
from pathlib import Path

from agentgate.database.connection import get_connection


def write_audit_log(
    request_id: str,
    tool_name: str,
    arguments: dict,
    decision: str,
    execution_status: str,
    db_path: Path | None = None,
):

    safe_arguments = {
        key: (
            "[REDACTED]"
            if key.lower() in {
                "body",
                "password",
                "api_key",
                "token",
            }
            else value
        )
        for key, value in arguments.items()
    }

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO audit_logs (
                request_id,
                tool_name,
                arguments,
                decision,
                execution_status
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                request_id,
                tool_name,
                json.dumps(safe_arguments, default=str),
                decision,
                execution_status,
            ),
        )