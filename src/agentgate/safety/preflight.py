from pathlib import Path
import sqlite3

from agentgate.database.connection import get_connection


PERMISSION_LEVELS = {
    "read": 1,
    "write": 2,
    "admin": 3,
}


def check_sufficient_access(
    tool_name: str,
    arguments: dict,
    db_path: Path | None = None,
) -> dict | None:

    if tool_name != "grant_permission":
        return None

    try:

        with get_connection(db_path) as conn:

            existing = conn.execute(
                """
                SELECT permission
                FROM access_permissions
                WHERE employee_id = ?
                AND resource = ?
                """,
                (
                    arguments["employee_id"],
                    arguments["resource"],
                ),
            ).fetchone()

    except sqlite3.Error:
        return None

    if existing is None:
        return None

    current = existing["permission"]
    requested = arguments["permission"]

    if PERMISSION_LEVELS[current] < PERMISSION_LEVELS[requested]:
        return None

    return {
        "success": True,
        "status": "skipped",
        "executed": False,
        "employee_id": arguments["employee_id"],
        "resource": arguments["resource"],
        "requested_permission": requested,
        "permission": current,
        "reason": "Existing permission is sufficient.",
    }