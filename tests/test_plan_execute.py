import json
from unittest.mock import Mock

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


def mock_llm(plan, execution, replanning):

    llm = Mock()

    planner = Mock()
    planner.invoke.return_value = plan

    replanner = Mock()
    replanner.invoke.side_effect = replanning

    llm.with_structured_output.side_effect = (
        lambda schema:
        planner if schema is Plan else replanner
    )

    llm.bind_tools.return_value = llm
    llm.invoke.side_effect = execution

    return llm, planner, replanner


def make_plan(*steps):

    return Plan(
        steps=[
            PlanStep(description=step)
            for step in steps
        ]
    )


def tool_call(name, args, call_id="call_1"):

    return AIMessage(
        content="",
        tool_calls=[{
            "name": name,
            "args": args,
            "id": call_id,
        }],
    )


def request(content):

    return {
        "messages": [
            HumanMessage(content=content)
        ],
        "request_id": "test_request",
    }


def test_multi_step_plan_execution(tmp_path):

    db_path = tmp_path / "plan.db"
    seed_database(db_path)

    llm, planner, replanner = mock_llm(
        plan=make_plan(
            "Find Sam Thomas.",
            "Inspect his permissions.",
        ),
        execution=[
            tool_call(
                "search_employees",
                {"name": "Sam Thomas"},
            ),
            tool_call(
                "view_permissions",
                {"employee_id": 2004},
                "call_2",
            ),
        ],
        replanning=[
            ReplanDecision(
                action="continue",
                steps=[
                    PlanStep(
                        description="Inspect employee 2004 permissions."
                    )
                ],
            ),
            ReplanDecision(
                action="finish",
                response="Sam has read access to support_documents.",
            ),
        ],
    )

    agent = build_plan_execute_agent(
        llm=llm,
        db_path=db_path,
    )

    result = agent.invoke(
        request("Show Sam's permissions."),
        config={"recursion_limit": 100},
    )

    assert len(result["completed_steps"]) == 2

    assert planner.invoke.call_count == 1
    assert replanner.invoke.call_count == 2

    observations = [
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage)
    ]

    assert len(observations) == 2

    permissions = json.loads(
        observations[-1].content
    )

    assert permissions == [{
        "resource": "support_documents",
        "permission": "read",
    }]
    assert llm.invoke.call_count == 2

    assert len(result["initial_plan"]) == 2

    assert len(result["completed_steps"]) == 2

    for step in result["completed_steps"]:

        observations = json.loads(step["observation"])

        tool_observations = [
            item
            for item in observations
            if "tool" in item
        ]

        assert len(tool_observations) == 1


def test_clarification_without_execution(tmp_path):

    llm, _, replanner = mock_llm(
        plan=Plan(
            action="clarify",
            response="Which customer?",
        ),
        execution=[],
        replanning=[],
    )

    agent = build_plan_execute_agent(
        llm=llm,
        tools=[],
        db_path=tmp_path / "clarify.db",
    )

    result = agent.invoke(
        request("Update the customer.")
    )

    assert result["planning_status"] == "clarify"
    assert result["completed_steps"] == []
    assert result["messages"][-1].content == "Which customer?"

    llm.invoke.assert_not_called()
    replanner.invoke.assert_not_called()


def test_policy_denial_stops_workflow(tmp_path):

    db_path = tmp_path / "denial.db"
    seed_database(db_path)

    llm, _, replanner = mock_llm(
        plan=make_plan(
            "Grant admin access.",
            "Verify the access.",
        ),
        execution=[
            tool_call(
                "grant_permission",
                {
                    "employee_id": 2004,
                    "resource": "billing_folder",
                    "permission": "admin",
                },
            )
        ],
        replanning=[],
    )

    agent = build_plan_execute_agent(
        llm=llm,
        db_path=db_path,
    )

    result = agent.invoke(
        request("Grant Sam admin access."),
        config={"recursion_limit": 100},
    )

    assert result["completed_steps"][0]["status"] == "denied"
    assert result["remaining_steps"] == []

    assert llm.invoke.call_count == 1
    replanner.invoke.assert_not_called()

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


def test_rejected_deletion_stops_dependent_email(tmp_path):

    db_path = tmp_path / "rejected.db"
    seed_database(db_path)

    llm, _, replanner = mock_llm(
        plan=make_plan(
            "Delete customer 1001.",
            "Send deletion confirmation email.",
        ),
        execution=[
            tool_call(
                "delete_customer",
                {"customer_id": 1001},
            )
        ],
        replanning=[],
    )

    agent = build_plan_execute_agent(
        llm=llm,
        db_path=db_path,
        checkpointer=InMemorySaver(),
        enable_approval=True,
    )

    config = {
        "configurable": {
            "thread_id": "reject_test",
        },
        "recursion_limit": 100,
    }

    result = agent.invoke(
        request("Delete customer 1001 and send email."),
        config=config,
    )

    pending = result["__interrupt__"][0].value

    assert pending["tool_name"] == "delete_customer"

    result = agent.invoke(
        Command(resume={
            "approval_id": pending["approval_id"],
            "decision": "reject",
        }),
        config=config,
    )

    assert result["completed_steps"][0]["status"] == "rejected"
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


def test_approved_mutation(tmp_path):

    db_path = tmp_path / "approved.db"
    seed_database(db_path)

    llm, _, _ = mock_llm(
        plan=make_plan(
            "Change customer 1001 status to inactive."
        ),
        execution=[
            tool_call(
                "update_customer_status",
                {
                    "customer_id": 1001,
                    "status": "inactive",
                },
            ),
        ],
        replanning=[
            ReplanDecision(
                action="finish",
                response="Customer status is now inactive.",
            )
        ],
    )

    agent = build_plan_execute_agent(
        llm=llm,
        db_path=db_path,
        checkpointer=InMemorySaver(),
        enable_approval=True,
    )

    config = {
        "configurable": {
            "thread_id": "approve_test",
        },
        "recursion_limit": 100,
    }

    result = agent.invoke(
        request("Set customer 1001 inactive."),
        config=config,
    )

    pending = result["__interrupt__"][0].value

    result = agent.invoke(
        Command(resume={
            "approval_id": pending["approval_id"],
            "decision": "approve",
        }),
        config=config,
    )

    assert not result.get("__interrupt__")

    with get_connection(db_path) as conn:

        customer = conn.execute(
            "SELECT status FROM customers WHERE id = 1001"
        ).fetchone()

    assert customer["status"] == "inactive"


def test_planning_failure_is_fail_closed(tmp_path):

    llm, planner, replanner = mock_llm(
        plan=None,
        execution=[],
        replanning=[],
    )

    planner.invoke.side_effect = RuntimeError(
        "Structured output failed."
    )

    agent = build_plan_execute_agent(
        llm=llm,
        tools=[],
        db_path=tmp_path / "failure.db",
    )

    result = agent.invoke(
        request("Perform an operation.")
    )

    assert result["planning_status"] == "failed"
    assert result["completed_steps"] == []

    llm.invoke.assert_not_called()
    replanner.invoke.assert_not_called()