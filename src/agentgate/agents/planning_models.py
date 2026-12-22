from typing import Literal, Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
    StrictInt
)

from agentgate.agents.plan_arguments import (
    ArgumentValue,
    ResultReference,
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

RECORD_MUTATION_TOOLS = frozenset({
    "delete_customer",
    "update_customer_status",
    "grant_permission",
})

class PlanStep(BaseModel):

    model_config = ConfigDict(extra="forbid")

    step_id: int = Field(gt=0, strict=True)

    description: str = Field(
        min_length=1,
        max_length=1000,
    )

    tool_name: ToolName

    arguments: dict[str, ArgumentValue] = Field(
        min_length=1,
    )

    depends_on: list[StrictInt] = Field(
        default_factory=list,
        max_length=8,
    )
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
        previous_ids = set()

        for index, step in enumerate(self.steps, start=1):

            if step.step_id != index:
                raise ValueError(
                    "Initial step IDs must be sequential."
                )

            for value in step.arguments.values():

                if isinstance(value, ResultReference):

                    if value.from_step not in previous_ids:
                        raise ValueError(
                            "References must point to earlier steps."
                        )
            if len(step.depends_on) != len(set(step.depends_on)):

                raise ValueError(
                    "Duplicate step dependencies."
                )

            if not set(step.depends_on).issubset(previous_ids):

                raise ValueError(
                    "Dependencies must reference earlier steps."
                )
            
            previous_ids.add(step.step_id)
            
        mutation_ids = [
            step.step_id
            for step in self.steps
            if step.tool_name in RECORD_MUTATION_TOOLS
        ]

        for step in self.steps:

            if step.tool_name == "send_email":

                if any(
                    mutation_id > step.step_id
                    for mutation_id in mutation_ids
                ):

                    raise ValueError(
                        "Emails must follow planned record mutations."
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

    step_id: int
    tool_name: ToolName
    tool_result: Any = None

    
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