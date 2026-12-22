import json
from pathlib import Path

from agentgate.database.connection import get_connection
from agentgate.safety.approval import create_approval_id
from agentgate.safety.models import Decision
from agentgate.safety.policy import evaluate_policy
from agentgate.safety.validation import validate_arguments
from agentgate.tools.mutations import execute_mutation


def execute_approved_operation(
    tool,
    call: dict,
    request_id: str,
    approvals: dict,
    db_path: Path | None = None,
) -> dict:

    name = call["name"]

    # Revalidate immediately before execution.
    args = validate_arguments(tool, call["args"])

    policy = evaluate_policy(name, args)

    if policy.decision != Decision.REQUIRE_APPROVAL:
        return {
            "status": "denied",
            "executed": False,
            "reason": "Operation is not eligible for approval.",
        }

    approval_id = create_approval_id(
        request_id=request_id,
        tool_call_id=call["id"],
        tool_name=name,
        arguments=args,
    )

    decision = approvals.get(approval_id)

    if decision not in ("approve", "reject"):
        return {
            "status": "approval_required",
            "executed": False,
            "reason": "No matching human approval.",
        }

    with get_connection(db_path) as conn:

        # Acquire a write lock before checking the ledger.
        conn.execute("BEGIN IMMEDIATE")

        existing = conn.execute(
            """
            SELECT decision, result
            FROM approval_executions
            WHERE approval_id = ?
            """,
            (approval_id,),
        ).fetchone()

        # Replay protection.
        if existing is not None:

            result = json.loads(existing["result"])

            return {
                **result,
                "replayed": True,
            }

        if decision == "reject":

            result = {
                "status": "rejected",
                "executed": False,
                "reason": "Human reviewer rejected the operation.",
            }

            execution_status = "blocked"

        else:

            mutation_result = execute_mutation(
                conn,
                name,
                args,
            )

            failed = "error" in mutation_result

            skipped = (
                mutation_result.get("status") == "skipped"
            )

            if failed:
                execution_status = "failed"

            elif skipped:
                execution_status = "skipped"

            else:
                execution_status = "success"

            result = {
                **mutation_result,
                "status": execution_status,
                "executed": not failed and not skipped,
                "approval_id": approval_id,
            }

        # Avoid storing email body text in the ledger.
        safe_args = {
            key: "[REDACTED]" if key == "body" else value
            for key, value in args.items()
        }

        # Mutation and ledger share one transaction.
        conn.execute(
            """
            INSERT INTO approval_executions (
                approval_id,
                request_id,
                tool_call_id,
                tool_name,
                arguments,
                decision,
                result
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                approval_id,
                request_id,
                call["id"],
                name,
                json.dumps(safe_args),
                decision,
                json.dumps(result),
            ),
        )

        # Audit entry is also part of the transaction.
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
                name,
                json.dumps(safe_args),
                f"human_{decision}",
                execution_status,
            ),
        )

        return result