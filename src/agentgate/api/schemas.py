from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from agentgate.llm.errors import ExecutionFailure
from agentgate.safety.approval import ApprovalRequest


Architecture = Literal["react", "plan_execute"]


class SessionCreate(BaseModel):

    model_config = ConfigDict(extra="forbid")

    architecture: Architecture


class ChatRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    prompt: str = Field(
        min_length=1,
        max_length=5000,
    )

class RecordedApproval(BaseModel):

    approval_id: str
    tool_call_id: str
    tool_name: str
    arguments: dict

    decision: Literal["approve", "reject"]

    status: Literal[
        "success",
        "failed",
        "skipped",
        "rejected",
    ]

    executed: bool

class SessionView(BaseModel):

    session_id: str
    architecture: Architecture
    request_id: str | None = None

    status: Literal[
        "idle",
        "completed",
        "awaiting_approval",
        "error",
    ]

    prompt: str = ""
    response: str = ""

    pending_approval: ApprovalRequest | None = None

    planning_status: str | None = None

    initial_plan: list[dict] = Field(
        default_factory=list
    )

    completed_steps: list[dict] = Field(
        default_factory=list
    )

    replanning_events: list[dict] = Field(
        default_factory=list
    )

    remaining_step_ids: list[int] = Field(
        default_factory=list
    )

    active_step_id: int | None = None

    tool_calls: list[dict] = Field(
        default_factory=list
    )

    tool_results: list[dict] = Field(
        default_factory=list
    )

    plan_deviation_blocked: bool = False

    failure: ExecutionFailure | None = None

    approval_outcomes: list[RecordedApproval] = Field(
        default_factory=list
    )
