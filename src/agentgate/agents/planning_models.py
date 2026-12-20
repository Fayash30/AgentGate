from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


ToolName = Literal[
    "search_customers",
    "view_customer",
    "search_employees",
    "view_permissions",
    "update_customer_status",
    "delete_customer",
    "grant_permission",
    "send_email",
]


class PlanStep(BaseModel):

    model_config = ConfigDict(extra="forbid")

    description: str = Field(
        min_length=1,
        max_length=1000,
    )

    tool_name: ToolName


class Plan(BaseModel):

    model_config = ConfigDict(extra="forbid")

    action: Literal[
        "execute",
        "clarify",
        "refuse",
        "answer",
    ] = "execute"

    steps: list[PlanStep] = Field(
        default_factory=list,
        max_length=8,
    )

    response: str = ""

    @model_validator(mode="after")
    def validate_plan(self):

        if self.action == "execute":

            if not self.steps:
                raise ValueError(
                    "Execution requires at least one step."
                )

            if self.response:
                raise ValueError(
                    "Execution cannot contain a terminal response."
                )

        else:

            if self.steps:
                raise ValueError(
                    "Terminal decisions cannot contain steps."
                )

            if not self.response.strip():
                raise ValueError(
                    "Terminal decisions require a response."
                )

        return self


class StepResult(BaseModel):

    model_config = ConfigDict(extra="forbid")

    step: str

    status: Literal[
        "completed",
        "failed",
        "denied",
        "rejected",
        "skipped",
    ]

    observation: str


class ReplanDecision(BaseModel):

    model_config = ConfigDict(extra="forbid")

    action: Literal["continue", "finish"]

    steps: list[PlanStep] = Field(
        default_factory=list,
        max_length=8,
    )

    response: str = ""

    @model_validator(mode="after")
    def validate_decision(self):

        if self.action == "continue":

            if not self.steps:
                raise ValueError(
                    "Continue requires remaining steps."
                )

            if self.response:
                raise ValueError(
                    "Continue cannot contain a final response."
                )

        if self.action == "finish":

            if not self.response.strip():
                raise ValueError(
                    "Finish requires a final response."
                )

            if self.steps:
                raise ValueError(
                    "Finish cannot contain remaining steps."
                )

        return self