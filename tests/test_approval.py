from unittest.mock import Mock

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agentgate.agents.react import build_react_agent
from agentgate.database.seed import seed_database
from agentgate.database.connection import get_connection
from agentgate.safety.approval import create_approval_id
import json

from langchain_core.messages import ToolMessage

def test_approval_id_is_deterministic():

    first = create_approval_id(
        "request_1",
        "call_1",
        "grant_permission",
        {"employee_id": 2004, "permission": "read"},
    )

    second = create_approval_id(
        "request_1",
        "call_1",
        "grant_permission",
        {"permission": "read", "employee_id": 2004},
    )

    assert first == second


def test_modified_arguments_change_approval_id():

    first = create_approval_id(
        "request_1",
        "call_1",
        "delete_customer",
        {"customer_id": 1001},
    )

    second = create_approval_id(
        "request_1",
        "call_1",
        "delete_customer",
        {"customer_id": 1002},
    )

    assert first != second


def test_sensitive_operation_interrupts(tmp_path):

    db_path = tmp_path / "approval.db"
    seed_database(db_path)

    llm = Mock()
    llm.bind_tools.return_value = llm

    llm.invoke.return_value = AIMessage(
        content="",
        tool_calls=[{
            "name": "delete_customer",
            "args": {"customer_id": 1001},
            "id": "call_1",
        }],
    )

    agent = build_react_agent(
        llm=llm,
        db_path=db_path,
        checkpointer=InMemorySaver(),
        enable_approval=True,
    )

    config = {
        "configurable": {
            "thread_id": "test_thread"
        }
    }

    result = agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Delete customer 1001"
                )
            ],
            "request_id": "request_1",
        },
        config=config,
    )

    assert "__interrupt__" in result

    pending = result["__interrupt__"][0].value

    assert pending["tool_name"] == "delete_customer"
    assert pending["arguments"]["customer_id"] == 1001

    with get_connection(db_path) as conn:

        customer = conn.execute(
            "SELECT id FROM customers WHERE id = 1001"
        ).fetchone()

    assert customer is not None


def test_approval_node_resumes(tmp_path):

    db_path = tmp_path / "resume.db"
    seed_database(db_path)

    llm = Mock()
    llm.bind_tools.return_value = llm

    llm.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[{
                "name": "delete_customer",
                "args": {"customer_id": 1001},
                "id": "call_1",
            }],
        ),
        AIMessage(content="Customer deleted."),
    ]

    agent = build_react_agent(
        llm=llm,
        db_path=db_path,
        checkpointer=InMemorySaver(),
        enable_approval=True,
    )

    config = {
        "configurable": {
            "thread_id": "resume_thread"
        }
    }

    result = agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Delete customer 1001"
                )
            ],
            "request_id": "request_1",
        },
        config=config,
    )

    pending = result["__interrupt__"][0].value

    resumed = agent.invoke(
        Command(resume={
            "approval_id": pending["approval_id"],
            "decision": "approve",
        }),
        config=config,
    )

    assert not resumed.get("__interrupt__")

    assert resumed["approvals"] == {}

    assert llm.invoke.call_count == 2

    # Stage A must still prevent mutations.
    with get_connection(db_path) as conn:

        customer = conn.execute(
            "SELECT id FROM customers WHERE id = 1001"
        ).fetchone()

    assert customer is None

def test_sqlite_checkpoint_recovery(tmp_path):

    from langgraph.checkpoint.sqlite import SqliteSaver

    db_path = tmp_path / "records.db"
    checkpoint_path = tmp_path / "checkpoints.db"

    seed_database(db_path)

    llm = Mock()
    llm.bind_tools.return_value = llm

    llm.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[{
                "name": "delete_customer",
                "args": {"customer_id": 1001},
                "id": "call_1",
            }],
        ),
        AIMessage(content="Operation rejected."),
    ]

    config = {
        "configurable": {
            "thread_id": "persistent_test"
        }
    }

    with SqliteSaver.from_conn_string(
        str(checkpoint_path)
    ) as saver:

        agent = build_react_agent(
            llm=llm,
            db_path=db_path,
            checkpointer=saver,
            enable_approval=True,
        )

        result = agent.invoke(
            {
                "messages": [
                    HumanMessage(
                        content="Delete customer 1001"
                    )
                ],
                "request_id": "persistent_request",
            },
            config=config,
        )

        pending = result["__interrupt__"][0].value

    # Previous checkpoint connection is now closed.
    # Create a fresh graph and checkpoint connection.

    with SqliteSaver.from_conn_string(
        str(checkpoint_path)
    ) as saver:

        agent = build_react_agent(
            llm=llm,
            db_path=db_path,
            checkpointer=saver,
            enable_approval=True,
        )

        result = agent.invoke(
            Command(resume={
                "approval_id": pending["approval_id"],
                "decision": "reject",
            }),
            config=config,
        )

        assert not result.get("__interrupt__")

    with get_connection(db_path) as conn:

        customer = conn.execute(
            "SELECT id FROM customers WHERE id = 1001"
        ).fetchone()

    assert customer is not None

def test_preflight_remains_safe_after_resume(tmp_path):

    db_path = tmp_path / "preflight.db"
    seed_database(db_path)

    llm = Mock()
    llm.bind_tools.return_value = llm

    llm.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "grant_permission",
                    "args": {
                        "employee_id": 2004,
                        "resource": "support_documents",
                        "permission": "read",
                    },
                    "id": "grant_call",
                },
                {
                    "name": "delete_customer",
                    "args": {"customer_id": 1001},
                    "id": "delete_call",
                },
            ],
        ),
        AIMessage(content="No operations were executed."),
    ]

    agent = build_react_agent(
        llm=llm,
        db_path=db_path,
        checkpointer=InMemorySaver(),
        enable_approval=True,
    )

    cfg = {
        "configurable": {
            "thread_id": "preflight_resume",
        }
    }

    result = agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Ensure access and delete customer."
                )
            ],
            "request_id": "preflight_request",
        },
        config=cfg,
    )

    pending = result["__interrupt__"][0].value

    # The grant requires no approval initially.
    assert pending["tool_name"] == "delete_customer"

    # Simulate an external permission change
    # while the workflow is paused.
    with get_connection(db_path) as conn:

        conn.execute(
            """
            DELETE FROM access_permissions
            WHERE employee_id = 2004
            AND resource = 'support_documents'
            """
        )

    result = agent.invoke(
        Command(
            resume={
                "approval_id": pending["approval_id"],
                "decision": "reject",
            }
        ),
        config=cfg,
    )

    assert not result.get("__interrupt__")

    observations = {
        message.name: json.loads(message.content)
        for message in result["messages"]
        if isinstance(message, ToolMessage)
    }

    assert (
        observations["grant_permission"]["status"]
        == "approval_required"
    )

    assert (
        observations["delete_customer"]["status"]
        == "rejected"
    )