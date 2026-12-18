import json
from pathlib import Path
from uuid import uuid4

from langchain_core.messages import ToolMessage
from pydantic import ValidationError

from agentgate.safety.audit import write_audit_log
from agentgate.safety.models import (
    Decision,
    ExecutionStatus,
)
from agentgate.safety.policy import evaluate_policy


class SafeToolExecutor:

    def __init__(self, tools, db_path: Path | None = None):

        self.tools = {
            tool.name: tool
            for tool in tools
        }

        self.db_path = db_path

    def execute(self, call: dict, request_id: str):

        name = call["name"]
        args = call["args"]
        tool = self.tools.get(name)

        def finish(decision, status, result):

            write_audit_log(
                request_id=request_id,
                tool_name=name,
                arguments=args,
                decision=decision,
                execution_status=status,
                db_path=self.db_path,
            )

            return ToolMessage(
                content=json.dumps(result, default=str),
                tool_call_id=call["id"],
                name=name,
            )

        # 1. Reject unknown tools.
        if tool is None:
            return finish(
                Decision.DENY,
                ExecutionStatus.BLOCKED,
                {
                    "status": "denied",
                    "reason": "Unknown tool.",
                },
            )

        # 2. Validate arguments.
        try:
            schema = tool.get_input_schema()

            if set(args) - set(schema.model_fields):
                raise ValueError("Unexpected arguments")

            validated_args = schema.model_validate(
                args,
                strict=True,
            ).model_dump()

        except (ValidationError, ValueError):
            return finish(
                Decision.DENY,
                ExecutionStatus.BLOCKED,
                {
                    "status": "denied",
                    "reason": "Invalid tool arguments.",
                },
            )

        # 3. Evaluate deterministic policy.
        policy = evaluate_policy(
            name,
            validated_args,
        )

        if policy.decision == Decision.DENY:
            return finish(
                policy.decision,
                ExecutionStatus.BLOCKED,
                {
                    "status": "denied",
                    "reason": policy.reason,
                },
            )

        # 4. Block approval-required actions.
        # Actual human approval comes in Phase 4.
        if policy.decision == Decision.REQUIRE_APPROVAL:
            return finish(
                policy.decision,
                ExecutionStatus.PENDING_APPROVAL,
                {
                    "status": "approval_required",
                    "reason": policy.reason,
                    "executed": False,
                },
            )

        # 5. Execute authorized tools only.
        try:
            result = tool.invoke(validated_args)

        except Exception:
            return finish(
                Decision.ALLOW,
                ExecutionStatus.FAILED,
                {
                    "status": "failed",
                    "reason": "Tool execution failed.",
                },
            )

        failed = (
            isinstance(result, dict)
            and "error" in result
        )

        return finish(
            Decision.ALLOW,
            (
                ExecutionStatus.FAILED
                if failed
                else ExecutionStatus.SUCCESS
            ),
            result,
        )

    def __call__(self, state):

        last_message = state["messages"][-1]
        request_id = state.get("request_id") or str(uuid4())

        results = [
            self.execute(call, request_id)
            for call in last_message.tool_calls
        ]

        return {
            "messages": results,
            "request_id": request_id,
        }