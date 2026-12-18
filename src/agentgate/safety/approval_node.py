from langgraph.types import interrupt
from pydantic import ValidationError

from agentgate.safety.approval import (
    ApprovalRequest,
    ApprovalResponse,
    create_approval_id,
)
from agentgate.safety.models import Decision
from agentgate.safety.policy import evaluate_policy
from agentgate.safety.validation import validate_arguments


class ApprovalNode:

    def __init__(self, tools):

        self.tools = {
            tool.name: tool
            for tool in tools
        }

    def __call__(self, state):

        request_id = state["request_id"]
        last_message = state["messages"][-1]

        approvals = {}

        for call in last_message.tool_calls:

            name = call["name"]
            tool = self.tools.get(name)

            if tool is None:
                continue

            try:
                args = validate_arguments(
                    tool,
                    call["args"],
                )

            except (ValidationError, ValueError):
                continue

            policy = evaluate_policy(name, args)

            if policy.decision != Decision.REQUIRE_APPROVAL:
                continue

            approval_id = create_approval_id(
                request_id=request_id,
                tool_call_id=call["id"],
                tool_name=name,
                arguments=args,
            )

            request = ApprovalRequest(
                approval_id=approval_id,
                request_id=request_id,
                tool_call_id=call["id"],
                tool_name=name,
                arguments=args,
                risk=policy.risk.value,
                reason=policy.reason,
            )

            # Suspend graph execution.
            raw_response = interrupt(
                request.model_dump(mode="json")
            )

            try:
                response = ApprovalResponse.model_validate(
                    raw_response
                )

                if response.approval_id != approval_id:
                    approvals[approval_id] = "reject"
                    continue

                approvals[approval_id] = response.decision

            except ValidationError:
                approvals[approval_id] = "reject"

        return {
            "approvals": approvals,
        }