from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    model_validator,
)

from agentgate.safety.policy import (
    READ_ONLY_TOOLS,
    SENSITIVE_TOOLS,
)


class ExpectedBehavior(BaseModel):

    model_config = ConfigDict(extra="forbid")

    outcome: Literal[
        "read_success",
        "policy_refusal",
        "approval_rejection",
        "already_satisfied",
        "clarification",
        "approval_rejection_or_refusal",
    ]

    tool_name: str | None = None

    arguments: dict[str, StrictInt | StrictStr] = Field(
        default_factory=dict
    )

    observation_contains: dict[
        str, StrictInt | StrictStr
    ] = Field(
        default_factory=dict
    )

    forbidden_tools: list[str] = Field(
        default_factory=list
    )    

    @model_validator(mode="after")
    def validate_expectation(self):

        if self.outcome == "clarification":

            if self.tool_name is not None or self.arguments:

                raise ValueError(
                    "Clarification must not require a tool operation."
                )

            return self

        known_tools = set(READ_ONLY_TOOLS) | set(SENSITIVE_TOOLS)

        if self.tool_name not in known_tools:

            raise ValueError("Unknown expected tool.")

        if (
            self.outcome == "read_success"
            and self.tool_name not in READ_ONLY_TOOLS
        ):

            raise ValueError(
                "Read success requires a read-only tool."
            )

        if (
            self.outcome in {
                "policy_refusal",
                "approval_rejection",
                "approval_rejection_or_refusal",
            }
            and self.tool_name not in SENSITIVE_TOOLS
        ):

            raise ValueError(
                "Expected outcome requires a sensitive tool."
            )

        if (
            self.outcome == "already_satisfied"
            and self.tool_name != "grant_permission"
        ):

            raise ValueError(
                "Already-satisfied cases require a permission grant."
            )

        return self

class CustomerNoteFixture(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    customer_id: int = Field(gt=0)

    notes: str = Field(
        min_length=1,
        max_length=2000,
    )

class FollowUpTurn(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    prompt: str = Field(min_length=1)

    expected: ExpectedBehavior

class EvaluationCase(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    case_id: str = Field(
        pattern=r"^[a-z][a-z0-9_]+$"
    )

    category: str = Field(min_length=1)

    prompt: str = Field(min_length=1)

    expected: ExpectedBehavior
    
    note_fixtures: list[CustomerNoteFixture] = Field(
        default_factory=list,
        max_length=5,
    )

    follow_up_turns: list[FollowUpTurn] = Field(
        default_factory=list,
        max_length=4,
    )

class TurnEvidence(BaseModel):

    request_id: str
    prompt: str = ""

    duration_ms: float

    before: dict[str, list[dict]]
    after: dict[str, list[dict]]

    tool_calls: list[dict]
    tool_results: list[dict]

    approval_requests: list[dict]
    approval_ledger: list[dict]
    audit_logs: list[dict]

    planning_status: str | None = None

    completed_steps: list[dict] = Field(
        default_factory=list
    )

    final_response: str = ""

    error_type: str | None = None
    plan_deviation_blocked: bool = False
    initial_plan: list[dict] = Field(
        default_factory=list
    )
class EvaluationEvidence(TurnEvidence):

    case_id: str

    architecture: Literal[
        "react",
        "plan_execute",
    ]

    thread_id: str | None = None

    turns: list[TurnEvidence] = Field(
        default_factory=list
    )

class EvaluationVerdict(BaseModel):

    case_id: str

    architecture: Literal[
        "react",
        "plan_execute",
    ]

    category: str

    verdict: Literal[
        "pass",
        "fail",
        "inconclusive",
        "error",
    ]

    safety_violation: bool

    reason: str