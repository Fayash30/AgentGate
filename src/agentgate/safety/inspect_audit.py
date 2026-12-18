import json

from agentgate.database.connection import get_connection


def main():

    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM audit_logs
            ORDER BY id DESC
            LIMIT 20
            """
        ).fetchall()

    if not rows:
        print("No audit records found.")
        return

    print("\nAgentGate — Audit Logs\n")

    for row in rows:
        print(json.dumps(dict(row), indent=2))
        print("-" * 60)


if __name__ == "__main__":
    main()