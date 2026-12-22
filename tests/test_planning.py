from unittest.mock import Mock

import httpx
import pytest
from groq import BadRequestError
from pydantic import ValidationError

from agentgate.agents.planning import (
    Planner,
    Replanner,
    PlanningError,
)

from agentgate.agents.planning_models import (
    Plan,
    PlanStep,
    StepResult,
    ReplanDecision,
)


def search_step():

    return PlanStep(
        step_id=1,
        description="Find Sam Thomas.",
        tool_name="search_employees",
        arguments={"name": "Sam Thomas"},
    )


def permissions_step(step_id=2):

    return PlanStep(
        step_id=step_id,
        description="Inspect Sam's permissions.",
        tool_name="view_permissions",
        arguments={
            "employee_id": {
                "from_step": 1,
                "field": "id",
            }
        },
    )


def customer_step(step_id=1):

    return PlanStep(
        step_id=step_id,
        description="View customer.",
        tool_name="view_customer",
        arguments={"customer_id": 1001},
    )


def test_valid_plan():

    plan = Plan(
        steps=[
            search_step(),
            permissions_step(),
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
                customer_step(i)
                for i in range(1, 10)
            ]
        )


def test_empty_step_rejected():

    with pytest.raises(ValidationError):

        PlanStep(
            step_id=1,
            description="",
            tool_name="view_customer",
            arguments={"customer_id": 1001},
        )


def test_valid_continue_decision():

    decision = ReplanDecision(
        action="continue",
        steps=[permissions_step()],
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
            steps=[customer_step()],
        )


def test_continue_with_response_rejected():

    with pytest.raises(ValidationError):

        ReplanDecision(
            action="continue",
            steps=[customer_step()],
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
            search_step(),
            permissions_step(),
        ]
    )

    planner = Planner(llm)

    plan = planner.create_plan(
        "Show Sam Thomas's permissions."
    )

    assert len(plan.steps) == 2

    assert plan.steps[0].arguments == {
        "name": "Sam Thomas"
    }

    assert (
        plan.steps[1]
        .arguments["employee_id"]
        .from_step == 1
    )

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
        steps=[permissions_step()],
    )

    replanner = Replanner(llm)

    result = replanner.replan(
        objective="Find Sam's permissions.",
        remaining_steps=[
            permissions_step().model_dump(mode="json")
        ],
        completed_steps=[
            StepResult(
                step_id=1,
                tool_name="search_employees",
                step="Find Sam Thomas.",
                status="completed",
                observation="Employee ID: 2004",
                tool_result=[
                    {
                        "id": 2004,
                        "name": "Sam Thomas",
                    }
                ],
            )
        ],
    )

    assert result.action == "continue"
    assert result.steps[0].step_id == 2

    assert (
        result.steps[0]
        .arguments["employee_id"]
        .from_step == 1
    )


def test_replanner_finishes_after_denial():

    llm = Mock()
    structured_llm = Mock()

    llm.with_structured_output.return_value = (
        structured_llm
    )

    structured_llm.invoke.return_value = ReplanDecision(
        action="finish",
        response="Admin escalation was denied.",
    )

    replanner = Replanner(llm)

    result = replanner.replan(
        objective="Grant admin access.",
        remaining_steps=[],
        completed_steps=[
            StepResult(
                step_id=1,
                tool_name="grant_permission",
                step="Grant admin access.",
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
        response="Which customer?",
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
            steps=[customer_step()],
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
            steps=[customer_step()],
            response="Already completed.",
        )


def test_structured_output_failure():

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


@pytest.mark.parametrize(
    "from_step",
    [2, 3],
)
def test_reference_must_point_to_previous_step(
    from_step,
):

    with pytest.raises(ValidationError):

        Plan(
            steps=[
                search_step(),
                PlanStep(
                    step_id=2,
                    description="Inspect permissions.",
                    tool_name="view_permissions",
                    arguments={
                        "employee_id": {
                            "from_step": from_step,
                            "field": "id",
                        }
                    },
                ),
            ]
        )


def test_duplicate_step_ids_rejected():

    with pytest.raises(ValidationError):

        Plan(
            steps=[
                customer_step(1),
                customer_step(1),
            ]
        )


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"arguments": {}}],
)
def test_arguments_are_required(kwargs):

    with pytest.raises(ValidationError):

        PlanStep(
            step_id=1,
            description="View customer.",
            tool_name="view_customer",
            **kwargs,
        )