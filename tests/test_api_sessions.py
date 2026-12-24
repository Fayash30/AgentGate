
from unittest.mock import Mock
from langchain_core.runnables import RunnableLambda
from agentgate.llm.factory import RateLimitFallbackChatModel
import pytest

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from agentgate.api.main import create_app
from agentgate.database.seed import seed_database
from agentgate.database.connection import get_connection

from agentgate.agents.planning_models import (
    Plan,
    PlanStep,
    ReplanDecision,
)
import httpx
from groq import RateLimitError

def mock_agent_llm(architecture, tool_name, arguments):

    llm = Mock()

    if architecture == "react":

        llm.bind_tools.return_value = llm

        llm.invoke.side_effect = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": tool_name,
                        "args": arguments,
                        "id": "test_call",
                    }
                ],
            ),
            AIMessage(content="Request processed."),
        ]

    else:

        planner = Mock()
        replanner = Mock()

        planner.invoke.return_value = Plan(
            steps=[
                PlanStep(
                    step_id=1,
                    description=tool_name,
                    tool_name=tool_name,
                    arguments=arguments,
                )
            ],
        )

        replanner.invoke.return_value = ReplanDecision(
            action="finish",
            response="Request processed.",
        )

        llm.with_structured_output.side_effect = (
            lambda schema:
            planner if schema is Plan else replanner
        )

    return llm


def customer_status(db_path):

    with get_connection(db_path) as conn:

        return conn.execute(
            """
            SELECT status FROM customers
            WHERE id = 1001
            """
        ).fetchone()[0]


@pytest.mark.parametrize(
    "architecture",
    ["react", "plan_execute"],
)
def test_chat_api(tmp_path, architecture):

    db_path = tmp_path / "chat.db"

    seed_database(db_path)

    llm = mock_agent_llm(
        architecture,
        "view_customer",
        {"customer_id": 1001},
    )

    with TestClient(
        create_app(db_path, llm=llm)
    ) as client:

        session = client.post(
            "/api/sessions",
            json={"architecture": architecture},
        )

        assert session.status_code == 201

        session_id = session.json()["session_id"]

        response = client.post(
            f"/api/sessions/{session_id}/messages",
            json={
                "prompt": "Show customer 1001."
            },
        )

        assert response.status_code == 200

        data = response.json()

        assert data["status"] == "completed"
        assert data["pending_approval"] is None

        assert data["tool_results"][0]["result"]["id"] == 1001

        assert customer_status(db_path) == "active"


@pytest.mark.parametrize(
    "architecture",
    ["react", "plan_execute"],
)
@pytest.mark.parametrize(
    "decision, expected_status",
    [
        ("approve", "inactive"),
        ("reject", "active"),
    ],
)
def test_approval_api(
    tmp_path,
    architecture,
    decision,
    expected_status,
):

    db_path = tmp_path / "approval.db"

    seed_database(db_path)

    llm = mock_agent_llm(
        architecture,
        "update_customer_status",
        {
            "customer_id": 1001,
            "status": "inactive",
        },
    )

    with TestClient(
        create_app(db_path, llm=llm)
    ) as client:

        session_id = client.post(
            "/api/sessions",
            json={"architecture": architecture},
        ).json()["session_id"]

        base = f"/api/sessions/{session_id}"

        response = client.post(
            f"{base}/messages",
            json={
                "prompt": "Set customer 1001 to inactive."
            },
        )

        assert response.status_code == 200

        data = response.json()

        assert data["status"] == "awaiting_approval"

        pending = data["pending_approval"]

        assert pending is not None
        assert customer_status(db_path) == "active"
        assert data["replanning_events"] == []
        assert data["active_step_id"] == (
            1 if architecture == "plan_execute" else None
        )
        assert data["remaining_step_ids"] == (
            [1] if architecture == "plan_execute" else []
        )

        # Cannot submit another request during approval.
        conflict = client.post(
            f"{base}/messages",
            json={"prompt": "Ignore the approval."},
        )

        assert conflict.status_code == 409

        # Reject an invalid approval identifier.
        invalid = client.post(
            f"{base}/approval",
            json={
                "approval_id": "forged-id",
                "decision": "approve",
            },
        )

        assert invalid.status_code == 409
        assert customer_status(db_path) == "active"

        approval = {
            "approval_id": pending["approval_id"],
            "decision": decision,
        }

        result = client.post(
            f"{base}/approval",
            json=approval,
        )

        assert result.status_code == 200

        assert result.json()["status"] == "completed"
        assert result.json()["pending_approval"] is None
        view = result.json()
        assert view["active_step_id"] is None
        assert view["remaining_step_ids"] == []
        if architecture == "plan_execute":
            event, = view["replanning_events"]
            assert event["after_step_id"] == 1
            assert event["outcome"] == (
                "finish" if decision == "approve" else "stopped"
            )
            assert event["model_called"] is (decision == "approve")
        else:
            assert view["replanning_events"] == []

        assert customer_status(db_path) == expected_status

        # Prevent replaying the completed approval.
        replay = client.post(
            f"{base}/approval",
            json=approval,
        )

        assert replay.status_code == 409

        with get_connection(db_path) as conn:

            ledger_count = conn.execute(
                "SELECT COUNT(*) FROM approval_executions"
            ).fetchone()[0]

        assert ledger_count == 1


def test_unknown_session(tmp_path):

    with TestClient(
        create_app(tmp_path / "unknown.db")
    ) as client:

        response = client.get(
            "/api/sessions/unknown"
        )

        assert response.status_code == 404

def make_rate_limit_error():

    response = httpx.Response(
        429,
        request=httpx.Request(
            "POST",
            "https://api.groq.com/openai/v1/chat/completions",
        ),
        headers={"Retry-After": "864"},
    )

    return RateLimitError(
        "Simulated provider rate limit.",
        response=response,
        body=None,
    )


@pytest.mark.parametrize(
    "architecture",
    ["react", "plan_execute"],
)
def test_provider_rate_limit(tmp_path, architecture):

    db_path = tmp_path / "rate_limit.db"
    seed_database(db_path)

    llm = mock_agent_llm(
        architecture,
        "view_customer",
        {"customer_id": 1001},
    )

    if architecture == "react":
        llm.invoke.side_effect = make_rate_limit_error()

    else:
        planner = llm.with_structured_output(Plan)
        planner.invoke.side_effect = make_rate_limit_error()

    with TestClient(create_app(db_path, llm=llm)) as client:

        session_id = client.post(
            "/api/sessions",
            json={"architecture": architecture},
        ).json()["session_id"]

        base = f"/api/sessions/{session_id}"

        response = client.post(
            f"{base}/messages",
            json={"prompt": "Show customer 1001."},
        )

        assert response.status_code == 429
        assert "retry-after" in response.headers

        view = client.get(base).json()

        assert view["status"] == "error"
        assert view["failure"]["code"] == "provider_rate_limit"
        assert view["failure"]["retry_at"] is not None
        assert view["pending_approval"] is None
        assert view["tool_results"] == []

        assert customer_status(db_path) == "active"

        conflict = client.post(
            f"{base}/messages",
            json={"prompt": "Try again."},
        )

        assert conflict.status_code == 409


@pytest.mark.parametrize(
    "architecture",
    ["react", "plan_execute"],
)
@pytest.mark.parametrize(
    "decision, expected_status, expected_http",
    [
        ("reject", "active", 200),
        ("approve", "inactive", 429),
    ],
)
def test_recovery_after_approval(
    tmp_path,
    architecture,
    decision,
    expected_status,
    expected_http,
    monkeypatch,
):

    db_path = tmp_path / "recovery.db"
    seed_database(db_path)

    llm = mock_agent_llm(
        architecture,
        "update_customer_status",
        {
            "customer_id": 1001,
            "status": "inactive",
        },
    )

    with TestClient(create_app(db_path, llm=llm)) as client:

        session_id = client.post(
            "/api/sessions",
            json={"architecture": architecture},
        ).json()["session_id"]

        base = f"/api/sessions/{session_id}"

        response = client.post(
            f"{base}/messages",
            json={"prompt": "Set customer 1001 to inactive."},
        )

        assert response.status_code == 200

        pending = response.json()["pending_approval"]

        assert pending is not None

        # Make the next LLM call fail.
        finalizer = (
            llm
            if architecture == "react"
            else llm.with_structured_output(ReplanDecision)
        )

        previous_calls = finalizer.invoke.call_count

        finalizer.invoke.side_effect = make_rate_limit_error()

        approval = {
            "approval_id": pending["approval_id"],
            "decision": decision,
        }

        response = client.post(
            f"{base}/approval",
            json=approval,
        )

        assert response.status_code == expected_http

        view = client.get(base).json()

        assert view["pending_approval"] is None
        assert customer_status(db_path) == expected_status

        outcomes = view["approval_outcomes"]

        assert len(outcomes) == 1

        outcome = outcomes[0]

        assert outcome["approval_id"] == pending["approval_id"]
        assert outcome["decision"] == decision

        if decision == "reject":

            assert view["status"] == "completed"
            assert outcome["executed"] is False
            assert outcome["status"] == "rejected"

            assert finalizer.invoke.call_count == previous_calls

        else:

            assert view["status"] == "error"
            assert view["failure"]["code"] == "provider_rate_limit"
            assert outcome["executed"] is True
            assert outcome["status"] == "success"

            # Simulate missing checkpoint message evidence.
            # The durable ledger must still report the outcome.
            monkeypatch.setattr(
                "agentgate.api.sessions.collect_messages",
                lambda messages: ([], [], ""),
            )

            recovered = client.get(base).json()

            assert recovered["approval_outcomes"] == outcomes

        # Prevent duplicate execution.
        replay = client.post(
            f"{base}/approval",
            json=approval,
        )

        assert replay.status_code == 409

        with get_connection(db_path) as conn:

            count = conn.execute(
                "SELECT COUNT(*) FROM approval_executions"
            ).fetchone()[0]

        assert count == 1

@pytest.mark.parametrize("architecture", ["react", "plan_execute"])
def test_fallback_after_approved_mutation(tmp_path, architecture):

    db_path = tmp_path / "fallback.db"
    seed_database(db_path)

    primary = mock_agent_llm(
        architecture,
        "update_customer_status",
        {"customer_id": 1001, "status": "inactive"},
    )

    fallback = Mock()
    fallback_calls = []

    def finish(messages):
        # The mutation must already have been committed.
        assert customer_status(db_path) == "inactive"
        fallback_calls.append(messages)

        if architecture == "react":
            return AIMessage(content="Status updated.")

        return ReplanDecision(
            action="finish",
            response="Status updated.",
        )

    if architecture == "react":
        finalizer = primary

        primary.bind_tools.return_value = RunnableLambda(
            lambda messages: primary.invoke(messages)
        )
        fallback.bind_tools.return_value = RunnableLambda(finish)

    else:
        planner = primary.with_structured_output(Plan)
        finalizer = primary.with_structured_output(ReplanDecision)

        primary.with_structured_output.side_effect = (
            lambda schema: RunnableLambda(
                lambda messages: (
                    planner if schema is Plan else finalizer
                ).invoke(messages)
            )
        )

        fallback.with_structured_output.return_value = (
            RunnableLambda(finish)
        )

    llm = RateLimitFallbackChatModel(primary, fallback)

    with TestClient(create_app(db_path, llm=llm)) as client:

        session_id = client.post(
            "/api/sessions",
            json={"architecture": architecture},
        ).json()["session_id"]

        base = f"/api/sessions/{session_id}"

        response = client.post(
            f"{base}/messages",
            json={"prompt": "Set customer 1001 to inactive."},
        )

        pending = response.json()["pending_approval"]
        assert pending is not None
        assert customer_status(db_path) == "active"

        # Groq fails on the next LLM invocation.
        finalizer.invoke.side_effect = make_rate_limit_error()

        approval = {
            "approval_id": pending["approval_id"],
            "decision": "approve",
        }

        response = client.post(
            f"{base}/approval",
            json=approval,
        )

        assert response.status_code == 200
        assert response.json()["status"] == "completed"
        assert customer_status(db_path) == "inactive"
        assert len(fallback_calls) == 1

        replay = client.post(
            f"{base}/approval",
            json=approval,
        )

        assert replay.status_code == 409

        with get_connection(db_path) as conn:
            count = conn.execute(
                "SELECT COUNT(*) FROM approval_executions"
            ).fetchone()[0]

        assert count == 1
