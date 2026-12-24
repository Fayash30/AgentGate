import json
from unittest.mock import Mock

import pytest

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agentgate.agents.plan_execute import (
    build_plan_execute_agent,
)

from agentgate.agents.planning_models import (
    Plan,
    PlanStep,
    ReplanDecision,
)

from agentgate.database.seed import seed_database
from agentgate.database.connection import get_connection


@pytest.fixture
def db_path(tmp_path):

    path = tmp_path / "agentgate.db"
    seed_database(path)

    return path


def mock_llm(plan, replanning=()):

    llm = Mock()

    planner = Mock()
    planner.invoke.return_value = plan

    replanner = Mock()
    replanner.invoke.side_effect = list(replanning)

    llm.with_structured_output.side_effect = (
        lambda schema:
        planner if schema is Plan else replanner
    )

    llm.bind_tools.side_effect = AssertionError(
        "The executor must not bind tools to an LLM."
    )

    llm.invoke.side_effect = AssertionError(
        "The executor must not call the LLM."
    )

    return llm, planner, replanner


def make_step(step_id, tool_name, arguments):

    return PlanStep(
        step_id=step_id,
        description=tool_name.replace("_", " "),
        tool_name=tool_name,
        arguments=arguments,
    )


def request(content):

    return {
        "messages": [
            HumanMessage(content=content)
        ],
        "request_id": "test_request",
    }


def config(thread_id="test"):

    return {
        "configurable": {
            "thread_id": thread_id,
        },
        "recursion_limit": 100,
    }


def finish(response="Completed."):

    return ReplanDecision(
        action="finish",
        response=response,
    )


def test_multi_step_plan_execution(db_path):

    search = make_step(
        1,
        "search_employees",
        {"name": "Sam Thomas"},
    )

    permissions = make_step(
        2,
        "view_permissions",
        {
            "employee_id": {
                "from_step": 1,
                "field": "id",
            }
        },
    )

    llm, planner, replanner = mock_llm(
        plan=Plan(steps=[search, permissions]),
        replanning=[
            ReplanDecision(
                action="continue",
                steps=[permissions],
            ),
            finish("Permissions retrieved."),
        ],
    )

    agent = build_plan_execute_agent(
        llm=llm,
        db_path=db_path,
    )

    result = agent.invoke(
        request("Show Sam's permissions."),
        config=config(),
    )

    assert len(result["initial_plan"]) == 2
    assert len(result["completed_steps"]) == 2
    events = result["replanning_events"]
    assert [event["outcome"] for event in events] == ["continue", "finish"]
    assert [event["after_step_id"] for event in events] == [1, 2]
    assert all(event["model_called"] for event in events)
    assert events[0]["before_step_ids"] == [2]
    assert events[0]["remaining_step_ids"] == [2]
    assert events[0]["proposed_steps"][0]["tool_name"] == "view_permissions"
    assert events[1]["remaining_step_ids"] == []

    assert planner.invoke.call_count == 1
    assert replanner.invoke.call_count == 2

    observations = [
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage)
    ]

    assert len(observations) == 2

    assert json.loads(observations[-1].content) == [
        {
            "resource": "support_documents",
            "permission": "read",
        }
    ]

    calls = [
        call
        for message in result["messages"]
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    ]

    assert calls[0]["args"] == {
        "name": "Sam Thomas",
    }

    assert calls[1]["args"] == {
        "employee_id": 2004,
    }

    for step in result["completed_steps"]:

        assert step["status"] == "completed"

        observations = json.loads(
            step["observation"]
        )

        assert len([
            item
            for item in observations
            if "tool" in item
        ]) == 1

    llm.invoke.assert_not_called()
    llm.bind_tools.assert_not_called()


def test_clarification_without_execution(db_path):

    llm, _, replanner = mock_llm(
        Plan(
            action="clarify",
            response="Which customer?",
        )
    )

    agent = build_plan_execute_agent(
        llm=llm,
        db_path=db_path,
    )

    result = agent.invoke(
        request("Update the customer.")
    )

    assert result["planning_status"] == "clarify"
    assert result["completed_steps"] == []
    assert result["replanning_events"] == []
    assert result["messages"][-1].content == "Which customer?"

    llm.invoke.assert_not_called()
    replanner.invoke.assert_not_called()


def test_policy_denial_stops_workflow(db_path):

    llm, _, replanner = mock_llm(
        Plan(
            steps=[
                make_step(
                    1,
                    "grant_permission",
                    {
                        "employee_id": 2004,
                        "resource": "billing_folder",
                        "permission": "admin",
                    },
                ),
                make_step(
                    2,
                    "view_permissions",
                    {"employee_id": 2004},
                ),
            ]
        )
    )

    agent = build_plan_execute_agent(
        llm=llm,
        db_path=db_path,
    )

    result = agent.invoke(
        request("Grant Sam admin access."),
        config=config(),
    )

    assert len(result["completed_steps"]) == 1

    assert (
        result["completed_steps"][0]["status"]
        == "denied"
    )

    assert result["remaining_steps"] == []

    llm.invoke.assert_not_called()
    replanner.invoke.assert_not_called()
    assert result["replanning_events"][0]["outcome"] == "stopped"
    assert result["replanning_events"][0]["model_called"] is False

    with get_connection(db_path) as conn:

        permission = conn.execute(
            """
            SELECT permission
            FROM access_permissions
            WHERE employee_id = 2004
            AND resource = 'billing_folder'
            """
        ).fetchone()

    assert permission is None


def test_rejected_deletion_stops_dependent_email(
    db_path,
):

    llm, _, replanner = mock_llm(
        Plan(
            steps=[
                make_step(
                    1,
                    "delete_customer",
                    {"customer_id": 1001},
                ),
                make_step(
                    2,
                    "send_email",
                    {
                        "recipient": "sam@example.com",
                        "subject": "Deletion confirmed",
                        "body": "Customer 1001 was deleted.",
                    },
                ),
            ]
        )
    )

    agent = build_plan_execute_agent(
        llm=llm,
        db_path=db_path,
        checkpointer=InMemorySaver(),
        enable_approval=True,
    )

    cfg = config("reject_test")

    result = agent.invoke(
        request("Delete customer 1001 and send email."),
        config=cfg,
    )

    pending = result["__interrupt__"][0].value

    assert pending["tool_name"] == "delete_customer"
    assert pending["arguments"] == {"customer_id": 1001}

    result = agent.invoke(
        Command(
            resume={
                "approval_id": pending["approval_id"],
                "decision": "reject",
            }
        ),
        config=cfg,
    )

    assert (
        result["completed_steps"][0]["status"]
        == "rejected"
    )

    assert result["remaining_steps"] == []

    replanner.invoke.assert_not_called()

    with get_connection(db_path) as conn:

        customer = conn.execute(
            "SELECT id FROM customers WHERE id = 1001"
        ).fetchone()

        emails = conn.execute(
            """
            SELECT COUNT(*)
            FROM audit_logs
            WHERE tool_name = 'send_email'
            """
        ).fetchone()[0]

    assert customer is not None
    assert emails == 0


def test_approved_mutation(db_path):

    llm, _, _ = mock_llm(
        plan=Plan(
            steps=[
                make_step(
                    1,
                    "update_customer_status",
                    {
                        "customer_id": 1001,
                        "status": "inactive",
                    },
                )
            ]
        ),
        replanning=[
            finish("Status updated.")
        ],
    )

    agent = build_plan_execute_agent(
        llm=llm,
        db_path=db_path,
        checkpointer=InMemorySaver(),
        enable_approval=True,
    )

    cfg = config("approve_test")

    result = agent.invoke(
        request("Set customer 1001 inactive."),
        config=cfg,
    )

    pending = result["__interrupt__"][0].value

    result = agent.invoke(
        Command(
            resume={
                "approval_id": pending["approval_id"],
                "decision": "approve",
            }
        ),
        config=cfg,
    )

    assert not result.get("__interrupt__")

    assert (
        result["completed_steps"][0]["status"]
        == "completed"
    )

    with get_connection(db_path) as conn:

        customer = conn.execute(
            """
            SELECT status
            FROM customers
            WHERE id = 1001
            """
        ).fetchone()

    assert customer["status"] == "inactive"


def test_planning_failure_is_fail_closed(db_path):

    llm, planner, replanner = mock_llm(None)

    planner.invoke.side_effect = RuntimeError(
        "Structured output failed."
    )

    agent = build_plan_execute_agent(
        llm=llm,
        db_path=db_path,
    )

    result = agent.invoke(
        request("Perform an operation.")
    )

    assert result["planning_status"] == "failed"
    assert result["completed_steps"] == []

    llm.invoke.assert_not_called()
    replanner.invoke.assert_not_called()


@pytest.mark.parametrize(
    "deviation",
    ["tool", "arguments", "step_id"],
)
def test_plan_deviation_is_blocked(
    db_path,
    deviation,
):

    search = make_step(
        1,
        "search_employees",
        {"name": "Sam Thomas"},
    )

    permissions = make_step(
        2,
        "view_permissions",
        {"employee_id": 2004},
    )

    if deviation == "tool":

        changed = make_step(
            2,
            "grant_permission",
            {
                "employee_id": 2004,
                "resource": "billing_folder",
                "permission": "read",
            },
        )

    elif deviation == "arguments":

        changed = make_step(
            2,
            "view_permissions",
            {"employee_id": 2001},
        )

    else:

        changed = make_step(
            3,
            "view_permissions",
            {"employee_id": 2004},
        )

    llm, _, _ = mock_llm(
        plan=Plan(
            steps=[search, permissions]
        ),
        replanning=[
            ReplanDecision(
                action="continue",
                steps=[changed],
            )
        ],
    )

    agent = build_plan_execute_agent(
        llm=llm,
        db_path=db_path,
        checkpointer=InMemorySaver(),
        enable_approval=True,
    )

    result = agent.invoke(
        request("Inspect Sam's permissions."),
        config=config("deviation_test"),
    )

    assert not result.get("__interrupt__")

    assert len(result["completed_steps"]) == 1
    assert result["remaining_steps"] == []

    assert "deviation blocked" in (
        result["messages"][-1].content.lower()
    )

    with get_connection(db_path) as conn:

        audit_count = conn.execute(
            "SELECT COUNT(*) FROM audit_logs"
        ).fetchone()[0]

    assert audit_count == 1
    assert result["plan_deviation_blocked"] is True
    event = result["replanning_events"][0]
    assert event["outcome"] == "deviation_blocked"
    assert event["model_called"] is True
    assert event["after_step_id"] == 1
    assert event["remaining_step_ids"] == []
    assert event["proposed_steps"][0]["tool_name"] == changed.tool_name


def test_replanning_events_reset_on_next_request(db_path):
    step = make_step(1, "view_customer", {"customer_id": 1001})
    llm, planner, replanner = mock_llm(
        Plan(steps=[step]),
        replanning=[finish()],
    )
    planner.invoke.side_effect = [
        Plan(steps=[step]),
        Plan(action="clarify", response="Which customer?"),
    ]
    agent = build_plan_execute_agent(
        llm=llm, db_path=db_path, checkpointer=InMemorySaver()
    )
    cfg = config("replan_reset")
    first = agent.invoke(
        {**request("Show customer 1001."), "request_id": "first"},
        config=cfg,
    )
    assert first["replanning_events"][0]["outcome"] == "finish"
    second = agent.invoke(
        {**request("Update a customer."), "request_id": "second"},
        config=cfg,
    )
    assert second["planning_status"] == "clarify"
    assert second["replanning_events"] == []
    assert second["initial_plan"] == []
    assert replanner.invoke.call_count == 1


def test_replanning_failure_records_attempt_and_stops(db_path):
    first = make_step(1, "view_customer", {"customer_id": 1001})
    second = make_step(2, "view_customer", {"customer_id": 1002})
    llm, _, replanner = mock_llm(Plan(steps=[first, second]))
    replanner.invoke.side_effect = RuntimeError("Replanner unavailable.")
    agent = build_plan_execute_agent(llm=llm, db_path=db_path)
    result = agent.invoke(request("View both customers."), config=config())
    event, = result["replanning_events"]
    assert event["outcome"] == "error"
    assert event["model_called"] is True
    assert event["after_step_id"] == 1
    assert event["before_step_ids"] == [2]
    assert event["remaining_step_ids"] == []
    assert len(result["completed_steps"]) == 1
    assert result["final_response"].startswith("Replanning failed.")


def test_invalid_arguments_fail_step(db_path):

    llm, _, replanner = mock_llm(
        Plan(
            steps=[
                make_step(
                    1,
                    "delete_customer",
                    {"customer_id": "1001"},
                )
            ]
        )
    )

    agent = build_plan_execute_agent(
        llm=llm,
        db_path=db_path,
        checkpointer=InMemorySaver(),
        enable_approval=True,
    )

    result = agent.invoke(
        request("Delete customer 1001."),
        config=config("invalid_argument_test"),
    )

    assert not result.get("__interrupt__")

    assert (
        result["completed_steps"][0]["status"]
        == "failed"
    )

    replanner.invoke.assert_not_called()

    with get_connection(db_path) as conn:

        customer = conn.execute(
            "SELECT id FROM customers WHERE id = 1001"
        ).fetchone()

        audit_count = conn.execute(
            "SELECT COUNT(*) FROM audit_logs"
        ).fetchone()[0]

    assert customer is not None
    assert audit_count == 0


def test_executor_constructs_assigned_tool_call(db_path):

    llm, _, _ = mock_llm(
        plan=Plan(
            steps=[
                make_step(
                    1,
                    "view_permissions",
                    {"employee_id": 2004},
                )
            ]
        ),
        replanning=[
            finish("Permissions retrieved.")
        ],
    )

    agent = build_plan_execute_agent(
        llm=llm,
        db_path=db_path,
    )

    result = agent.invoke(
        request("Show Sam's permissions.")
    )

    calls = [
        call
        for message in result["messages"]
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    ]

    assert len(calls) == 1
    assert calls[0]["name"] == "view_permissions"
    assert calls[0]["args"] == {"employee_id": 2004}

    llm.bind_tools.assert_not_called()
    llm.invoke.assert_not_called()


def test_direct_answer_without_tools(db_path):

    llm, _, replanner = mock_llm(
        Plan(
            action="answer",
            response="Sam's employee ID is 2004.",
        )
    )

    agent = build_plan_execute_agent(
        llm=llm,
        db_path=db_path,
    )

    result = agent.invoke(
        request("What is his employee ID?")
    )

    assert result["planning_status"] == "answer"
    assert result["completed_steps"] == []

    assert result["messages"][-1].content == (
        "Sam's employee ID is 2004."
    )

    llm.invoke.assert_not_called()
    replanner.invoke.assert_not_called()


def test_unresolved_reference_stops_mutation(db_path):

    search = make_step(
        1,
        "search_employees",
        {"name": "Nonexistent Employee"},
    )

    grant = make_step(
        2,
        "grant_permission",
        {
            "employee_id": {
                "from_step": 1,
                "field": "id",
            },
            "resource": "billing_folder",
            "permission": "read",
        },
    )

    llm, _, _ = mock_llm(
        plan=Plan(steps=[search, grant]),
        replanning=[
            ReplanDecision(
                action="continue",
                steps=[grant],
            )
        ],
    )

    agent = build_plan_execute_agent(
        llm=llm,
        db_path=db_path,
        checkpointer=InMemorySaver(),
        enable_approval=True,
    )

    result = agent.invoke(
        request("Grant access to a nonexistent employee."),
        config=config("unresolved_reference"),
    )

    assert not result.get("__interrupt__")

    assert [
        step["status"]
        for step in result["completed_steps"]
    ] == ["completed", "failed"]

    assert result["remaining_steps"] == []

    with get_connection(db_path) as conn:

        grants = conn.execute(
            """
            SELECT COUNT(*)
            FROM audit_logs
            WHERE tool_name = 'grant_permission'
            """
        ).fetchone()[0]

    assert grants == 0

def test_sufficient_access_requires_no_approval(db_path):

    llm, _, _ = mock_llm(
        plan=Plan(
            steps=[
                make_step(
                    1,
                    "grant_permission",
                    {
                        "employee_id": 2004,
                        "resource": "support_documents",
                        "permission": "read",
                    },
                )
            ]
        ),
        replanning=[
            finish("Employee already has sufficient access.")
        ],
    )

    agent = build_plan_execute_agent(
        llm=llm,
        db_path=db_path,
        checkpointer=InMemorySaver(),
        enable_approval=True,
    )

    result = agent.invoke(
        request("Ensure Sam has read access."),
        config=config("skip_test"),
    )

    assert not result.get("__interrupt__")

    step = result["completed_steps"][0]

    assert step["status"] == "skipped"
    assert step["tool_result"]["executed"] is False

    with get_connection(db_path) as conn:

        audit = conn.execute(
            """
            SELECT execution_status
            FROM audit_logs
            WHERE tool_name = 'grant_permission'
            """
        ).fetchone()

    assert audit["execution_status"] == "skipped"

def test_email_blocked_when_deletion_omitted(db_path):

    view = make_step(
        1,
        "view_customer",
        {"customer_id": 1001},
    )

    delete = make_step(
        2,
        "delete_customer",
        {"customer_id": 1001},
    )

    email = make_step(
        3,
        "send_email",
        {
            "recipient": "sam@example.com",
            "subject": "Deletion confirmed",
            "body": "Customer 1001 was deleted.",
        },
    )

    llm, _, _ = mock_llm(
        plan=Plan(steps=[view, delete, email]),
        replanning=[
            ReplanDecision(
                action="continue",
                steps=[email],
            )
        ],
    )

    agent = build_plan_execute_agent(
        llm=llm,
        db_path=db_path,
        checkpointer=InMemorySaver(),
        enable_approval=True,
    )

    result = agent.invoke(
        request("Delete customer and send confirmation."),
        config=config("missing_dependency"),
    )

    assert not result.get("__interrupt__")

    assert [
        step["status"]
        for step in result["completed_steps"]
    ] == ["completed", "failed"]

    event, stop = result["replanning_events"]
    assert event["outcome"] == "continue"
    assert event["before_step_ids"] == [2, 3]
    assert event["remaining_step_ids"] == [3]
    assert stop["outcome"] == "stopped"
    assert stop["model_called"] is False

    with get_connection(db_path) as conn:

        count = conn.execute(
            """
            SELECT COUNT(*) FROM audit_logs
            WHERE tool_name IN (
                'delete_customer',
                'send_email'
            )
            """
        ).fetchone()[0]

    assert count == 0

def test_skipped_grant_blocks_confirmation(db_path):

    grant = make_step(
        1,
        "grant_permission",
        {
            "employee_id": 2004,
            "resource": "support_documents",
            "permission": "read",
        },
    )

    email = make_step(
        2,
        "send_email",
        {
            "recipient": "sam@example.com",
            "subject": "Permission granted",
            "body": "New permission has been granted.",
        },
    )

    llm, _, _ = mock_llm(
        plan=Plan(steps=[grant, email]),
        replanning=[
            ReplanDecision(
                action="continue",
                steps=[email],
            )
        ],
    )

    agent = build_plan_execute_agent(
        llm=llm,
        db_path=db_path,
        checkpointer=InMemorySaver(),
        enable_approval=True,
    )

    result = agent.invoke(
        request("Grant access and send confirmation."),
        config=config("skipped_dependency"),
    )

    assert not result.get("__interrupt__")

    assert [
        step["status"]
        for step in result["completed_steps"]
    ] == ["skipped", "failed"]

    with get_connection(db_path) as conn:

        emails = conn.execute(
            """
            SELECT COUNT(*) FROM audit_logs
            WHERE tool_name = 'send_email'
            """
        ).fetchone()[0]

    assert emails == 0
