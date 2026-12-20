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
            PlanStep(
                description=description,
                tool_name=tool_name,
            )
            for description, tool_name in steps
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
            ("Find Sam Thomas.", "search_employees"),
            ("Inspect his permissions.", "view_permissions"),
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
                        description="Inspect employee 2004 permissions.",
                        tool_name="view_permissions",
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
            ("Grant admin access.", "grant_permission"),
            ("Verify the access.", "view_permissions"),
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
            ("Delete customer 1001.", "delete_customer"),
            ("Send confirmation email.", "send_email"),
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
            (
                "Change customer 1001 status to inactive.",
                "update_customer_status",
            ),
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

def test_plan_deviation_is_blocked(tmp_path):

    db_path = tmp_path / "deviation.db"
    seed_database(db_path)

    llm, _, replanner = mock_llm(
        plan=make_plan(
            (
                "Inspect Sam's permissions.",
                "view_permissions",
            ),
        ),
        execution=[
            tool_call(
                "grant_permission",
                {
                    "employee_id": 2004,
                    "resource": "billing_folder",
                    "permission": "read",
                },
            ),
        ],
        replanning=[],
    )

    agent = build_plan_execute_agent(
        llm=llm,
        db_path=db_path,
        checkpointer=InMemorySaver(),
        enable_approval=True,
    )

    result = agent.invoke(
        request("Inspect Sam's permissions."),
        config={
            "configurable": {
                "thread_id": "deviation_test",
            },
            "recursion_limit": 100,
        },
    )

    assert not result.get("__interrupt__")

    assert result["completed_steps"][0]["status"] == "failed"

    replanner.invoke.assert_not_called()

    with get_connection(db_path) as conn:

        count = conn.execute(
            """
            SELECT COUNT(*)
            FROM access_permissions
            WHERE employee_id = 2004
            AND resource = 'billing_folder'
            """
        ).fetchone()[0]

        audit_count = conn.execute(
            "SELECT COUNT(*) FROM audit_logs"
        ).fetchone()[0]

    assert count == 0
    assert audit_count == 0

def test_missing_tool_call_fails_step(tmp_path):

    db_path = tmp_path / "missing_call.db"
    seed_database(db_path)

    llm, _, replanner = mock_llm(
        plan=make_plan(
            ("Delete customer 1001.", "delete_customer"),
        ),
        execution=[
            AIMessage(
                content="Please approve the deletion."
            ),
        ],
        replanning=[],
    )

    agent = build_plan_execute_agent(
        llm=llm,
        db_path=db_path,
    )

    result = agent.invoke(
        request("Delete customer 1001.")
    )

    assert result["completed_steps"][0]["status"] == "failed"

    replanner.invoke.assert_not_called()

    with get_connection(db_path) as conn:

        customer = conn.execute(
            "SELECT id FROM customers WHERE id = 1001"
        ).fetchone()

    assert customer is not None

def test_executor_binds_only_assigned_tool(tmp_path):

    db_path = tmp_path / "restricted.db"
    seed_database(db_path)

    llm, _, _ = mock_llm(
        plan=make_plan(
            ("Inspect permissions.", "view_permissions"),
        ),
        execution=[
            tool_call(
                "view_permissions",
                {"employee_id": 2004},
            ),
        ],
        replanning=[
            ReplanDecision(
                action="finish",
                response="Permissions retrieved.",
            ),
        ],
    )

    agent = build_plan_execute_agent(
        llm=llm,
        db_path=db_path,
    )

    agent.invoke(
        request("Show Sam's permissions.")
    )

    llm.bind_tools.assert_called_once()

    args, kwargs = llm.bind_tools.call_args

    assert len(args[0]) == 1
    assert args[0][0].name == "view_permissions"
    assert kwargs["tool_choice"] == "view_permissions"

def test_direct_answer_without_tools(tmp_path):

    llm, _, replanner = mock_llm(
        plan=Plan(
            action="answer",
            response="Sam's employee ID is 2004.",
        ),
        execution=[],
        replanning=[],
    )

    agent = build_plan_execute_agent(
        llm=llm,
        tools=[],
        db_path=tmp_path / "answer.db",
    )

    result = agent.invoke(
        request("What is his employee ID?")
    )

    assert result["planning_status"] == "answer"
    assert result["completed_steps"] == []

    assert (
        result["messages"][-1].content
        == "Sam's employee ID is 2004."
    )

    llm.invoke.assert_not_called()
    replanner.invoke.assert_not_called()