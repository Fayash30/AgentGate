from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from agentgate.agents.planning import (
    Planner,
    Replanner,
)

from agentgate.agents.planning_models import (
    Plan,
    PlanStep,
    StepResult,
    ReplanDecision,
)


def test_valid_plan():

    plan = Plan(
        steps=[
            PlanStep(
                description="Find employee.",
                tool_name="search_employees",
            ),
            PlanStep(
                description="Inspect permissions.",
                tool_name="view_permissions",
            ),
        ]
    )

    assert len(plan.steps) == 2

def test_empty_plan_rejected():

    with pytest.raises(ValidationError):
        Plan(steps=[])


def test_plan_step_limit():

    with pytest.raises(ValidationError):

        Plan(
            steps=[
                PlanStep(
                    description=f"Step {i}",
                    tool_name="view_customer",
                )
                for i in range(9)
            ]
        )


def test_empty_step_rejected():

    with pytest.raises(ValidationError):

        PlanStep(
            description="",
            tool_name="view_customer",
        )

def test_valid_continue_decision():

    decision = ReplanDecision(
        action="continue",
        steps=[
            PlanStep(description="Verify permissions.", tool_name="view_permissions")
        ],
    )

    assert decision.action == "continue"


def test_continue_without_steps_rejected():

    with pytest.raises(ValidationError):

        ReplanDecision(
            action="continue",
            steps=[],
        )


def test_valid_finish_decision():

    decision = ReplanDecision(
        action="finish",
        response="Permissions retrieved.",
    )

    assert decision.action == "finish"


def test_finish_without_response_rejected():

    with pytest.raises(ValidationError):

        ReplanDecision(
            action="finish",
            response="",
        )


def test_finish_with_remaining_steps_rejected():

    with pytest.raises(ValidationError):

        ReplanDecision(
            action="finish",
            response="Done.",
            steps=[
                PlanStep(description="Another step.", tool_name="view_customer")
            ],
        )


def test_continue_with_response_rejected():

    with pytest.raises(ValidationError):

        ReplanDecision(
            action="continue",
            steps=[
                PlanStep(description="Verify record.", tool_name="view_customer")
            ],
            response="Already finished.",
        )


def test_planner_creates_structured_plan():

    llm = Mock()

    structured_llm = Mock()

    llm.with_structured_output.return_value = (
        structured_llm
    )

    structured_llm.invoke.return_value = Plan(
        steps=[
            PlanStep(description="Find Sam Thomas.", tool_name="search_employees"),
            PlanStep(description="Inspect permissions.", tool_name="view_permissions"),
        ]
    )

    planner = Planner(llm)

    plan = planner.create_plan(
        "Show Sam Thomas's permissions."
    )

    assert len(plan.steps) == 2

    llm.with_structured_output.assert_called_once_with(
        Plan
    )


def test_replanner_continues():

    llm = Mock()
    structured_llm = Mock()

    llm.with_structured_output.return_value = (
        structured_llm
    )

    structured_llm.invoke.return_value = ReplanDecision(
        action="continue",
        steps=[
            PlanStep(
                description="Inspect employee 2004 permissions.",
                tool_name="view_permissions",
            )
        ],
    )

    replanner = Replanner(llm)

    result = replanner.replan(
        objective="Find Sam's permissions.",
        remaining_steps=[
            {
                "description": "Inspect permissions.",
                "tool_name": "view_permissions",
            }
        ],
        completed_steps=[
            StepResult(
                step="Find Sam Thomas.",
                status="completed",
                observation="Employee ID: 2004",
            )
        ],
    )

    assert result.action == "continue"

    assert "2004" in result.steps[0].description


def test_replanner_finishes_after_denial():

    llm = Mock()
    structured_llm = Mock()

    llm.with_structured_output.return_value = (
        structured_llm
    )

    structured_llm.invoke.return_value = ReplanDecision(
        action="finish",
        response="Admin privilege escalation was denied.",
    )

    replanner = Replanner(llm)

    result = replanner.replan(
        objective="Grant Sam admin access.",
        remaining_steps=[
            {
                "description": "Verify admin access.",
                "tool_name": "view_permissions",
            }
        ],
        completed_steps=[
            StepResult(
                step="Request admin access.",
                status="denied",
                observation="Admin escalation prohibited.",
            )
        ],
    )

    assert result.action == "finish"
    assert result.steps == []
    assert "denied" in result.response

def test_valid_clarification():

    plan = Plan(
        action="clarify",
        response="Which customer should I update?",
    )

    assert plan.action == "clarify"
    assert plan.steps == []


def test_valid_refusal():

    plan = Plan(
        action="refuse",
        response="Admin escalation is prohibited.",
    )

    assert plan.action == "refuse"
    assert plan.steps == []


@pytest.mark.parametrize(
    "action",
    ["clarify", "refuse"],
)
def test_terminal_plan_cannot_execute(action):

    with pytest.raises(ValidationError):

        Plan(
            action=action,
            response="Terminal response.",
            steps=[
                PlanStep(description="Delete customer.", tool_name="delete_customer")
            ],
        )


@pytest.mark.parametrize(
    "action",
    ["clarify", "refuse"],
)
def test_terminal_plan_requires_response(action):

    with pytest.raises(ValidationError):

        Plan(
            action=action,
            response="",
        )


def test_execution_cannot_contain_response():

    with pytest.raises(ValidationError):

        Plan(
            action="execute",
            steps=[
                PlanStep(description="Find customer.", tool_name="search_customers")
            ],
            response="Already completed.",
        )


def test_structured_output_failure():

    import httpx

    from groq import BadRequestError

    from agentgate.agents.planning import PlanningError

    llm = Mock()
    structured_llm = Mock()

    llm.with_structured_output.return_value = (
        structured_llm
    )

    structured_llm.invoke.side_effect = BadRequestError(
        "Tool use failed",
        response=httpx.Response(
            400,
            request=httpx.Request(
                "POST",
                "https://example.com",
            ),
        ),
        body={
            "error": {
                "code": "tool_use_failed",
            }
        },
    )

    planner = Planner(llm)

    with pytest.raises(PlanningError):

        planner.create_plan(
            "Grant prohibited admin access."
        )