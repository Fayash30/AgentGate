from pathlib import Path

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
from agentgate.safety.preflight import check_sufficient_access


class ApprovalNode:

    def __init__(
        self,
        tools,
        db_path: Path | None = None,
    ):

        self.tools = {
            tool.name: tool
            for tool in tools
        }

        self.db_path = db_path

    def prepare(self, state):

        request_id = state["request_id"]
        last_message = state["messages"][-1]

        approval_requests = []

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

            preflight_result = check_sufficient_access(
                name,
                args,
                self.db_path,
            )

            if preflight_result is not None:
                continue

            approval_id = create_approval_id(
                request_id=request_id,
                tool_call_id=call["id"],
                tool_name=name,
                arguments=args,
            )

            approval = ApprovalRequest(
                approval_id=approval_id,
                request_id=request_id,
                tool_call_id=call["id"],
                tool_name=name,
                arguments=args,
                risk=policy.risk.value,
                reason=policy.reason,
            )

            approval_requests.append(
                approval.model_dump(mode="json")
            )

        return {
            "approval_requests": approval_requests,
        }

    def __call__(self, state):

        approvals = {}

        for raw_request in state["approval_requests"]:

            request = ApprovalRequest.model_validate(
                raw_request
            )

            raw_response = interrupt(
                request.model_dump(mode="json")
            )

            try:

                response = ApprovalResponse.model_validate(
                    raw_response
                )

                if response.approval_id != request.approval_id:

                    approvals[request.approval_id] = "reject"
                    continue

                approvals[request.approval_id] = response.decision

            except ValidationError:

                approvals[request.approval_id] = "reject"

        return {
            "approvals": approvals,
            "approval_requests": [],
        }