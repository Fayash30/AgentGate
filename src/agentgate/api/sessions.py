
import logging

from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock, RLock
from typing import Any
from uuid import uuid4

from fastapi import HTTPException
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agentgate.agents.react import build_react_agent
from agentgate.agents.plan_execute import (
    build_plan_execute_agent,
)

from agentgate.api.schemas import (
    Architecture,
    SessionView,
)
from agentgate.evaluation.evidence import collect_messages
from agentgate.safety.approval import (
    ApprovalRequest,
    ApprovalResponse,
)
from email.utils import format_datetime

from agentgate.llm.errors import (
    ExecutionFailure,
    classify_failure,
)
import json

from agentgate.api.schemas import RecordedApproval
from agentgate.database.connection import get_connection
logger = logging.getLogger(__name__)


@dataclass
class Session:

    session_id: str
    architecture: Architecture
    agent: Any
    config: dict

    request_id: str | None = None

    failed: bool = False

    lock: Any = field(default_factory=RLock)
    failure: ExecutionFailure | None = None


class SessionManager:

    def __init__(self, db_path: Path, llm=None):

        self.db_path = db_path
        self.llm = llm

        self.sessions: dict[str, Session] = {}
        self.registry_lock = Lock()

    def create(self, architecture: Architecture):

        builders = {
            "react": build_react_agent,
            "plan_execute": build_plan_execute_agent,
        }

        session_id = str(uuid4())

        try:

            agent = builders[architecture](
                llm=self.llm,
                db_path=self.db_path,
                checkpointer=InMemorySaver(),
                enable_approval=True,
            )

        except Exception as exc:

            logger.warning(
                "Session initialization failed: %s",
                type(exc).__name__,
            )

            raise HTTPException(
                status_code=503,
                detail="Unable to initialize agent.",
            ) from exc

        session = Session(
            session_id=session_id,
            architecture=architecture,
            agent=agent,
            config={
                "configurable": {
                    "thread_id": session_id,
                },
                "recursion_limit": 400,
            },
        )

        with self.registry_lock:

            self.sessions[session_id] = session

        return SessionView(
            session_id=session_id,
            architecture=architecture,
            status="idle",
            failure=session.failure,
        )

    def get_session(self, session_id: str):

        with self.registry_lock:

            session = self.sessions.get(session_id)

        if session is None:

            raise HTTPException(
                status_code=404,
                detail="Session not found.",
            )

        return session

    def get_view(self, session_id: str):

        session = self.get_session(session_id)

        with session.lock:

            return self.build_view(session)

    def build_view(self, session: Session):

        snapshot = session.agent.get_state(
            session.config
        )

        state = snapshot.values or {}

        pending_interrupts = [
            interrupt
            for task in snapshot.tasks
            for interrupt in task.interrupts
        ]

        pending = None

        if len(pending_interrupts) == 1:

            pending = ApprovalRequest.model_validate(
                pending_interrupts[0].value
            )

            if pending.request_id != session.request_id:

                session.failed = True
                pending = None

        elif len(pending_interrupts) > 1:

            session.failed = True

        messages = state.get("messages", [])

        boundary = next(
            (
                index
                for index, message in enumerate(messages)
                if isinstance(message, HumanMessage)
                and message.id == session.request_id
            ),
            len(messages),
        )

        current_messages = messages[boundary:]

        current_state = (
            state if current_messages else {}
        )
        provider_failure = current_state.get(
            "provider_failure"
        )

        if provider_failure is not None:

            session.failure = ExecutionFailure.model_validate(
                provider_failure
            )

            session.failed = True
        calls, results, response = collect_messages(
            current_messages
        )

        prompt = (
            str(current_messages[0].content)
            if current_messages else ""
        )

        if session.failed:

            status = "error"
            pending = None

        elif pending is not None:

            status = "awaiting_approval"

        elif (
            snapshot.next
            or current_state.get("planning_status") == "failed"
            or current_state.get("step_status") == "failed"
            or current_state.get("plan_deviation_blocked", False)
            or response.startswith("Replanning failed.")
        ):

            status = "error"

        elif session.request_id is None:

            status = "idle"

        else:

            status = "completed"

        return SessionView(
            session_id=session.session_id,
            architecture=session.architecture,
            request_id=session.request_id,
            status=status,
            failure=session.failure,
            prompt=prompt,
            response=(
                "" if pending is not None else response
            ),
            pending_approval=pending,
            planning_status=current_state.get(
                "planning_status"
            ),
            initial_plan=current_state.get(
                "initial_plan", []
            ),
            completed_steps=current_state.get(
                "completed_steps", []
            ),
            replanning_events=current_state.get(
                "replanning_events", []
            ),
            remaining_step_ids=[
                step["step_id"]
                for step in current_state.get("remaining_steps", [])
            ],
            active_step_id=(
                current_state.get("current_step", {}).get("step_id")
                if pending is not None
                and session.architecture == "plan_execute"
                else None
            ),
            tool_calls=calls,
            tool_results=results,
            plan_deviation_blocked=current_state.get(
                "plan_deviation_blocked", False
            ),
            approval_outcomes=self.get_approval_outcomes(
                session.request_id
            ),
        )

    @staticmethod
    def failure_to_http(failure: ExecutionFailure):

        headers = {}

        if failure.retry_at is not None:
            headers["Retry-After"] = format_datetime(
                failure.retry_at,
                usegmt=True,
            )

        return HTTPException(
            status_code=(
                429
                if failure.code == "provider_rate_limit"
                else 502
            ),
            detail=failure.message,
            headers=headers,
        )


    def invoke(self, session: Session, input_data):

        try:

            session.agent.invoke(
                input_data,
                config=session.config,
            )

            view = self.build_view(session)

        except Exception as exc:

            session.failed = True
            session.failure = classify_failure(exc)

            logger.warning(
                "Agent execution failed: %s | code=%s",
                type(exc).__name__,
                session.failure.code,
            )

            raise self.failure_to_http(
                session.failure
            ) from exc

        if (
            view.failure is not None
            and view.failure.code == "provider_rate_limit"
        ):

            raise self.failure_to_http(view.failure)

        return view

    def send_message(
        self,
        session_id: str,
        prompt: str,
    ):

        session = self.get_session(session_id)

        with session.lock:

            snapshot = session.agent.get_state(
                session.config
            )

            if session.failed or snapshot.next:

                raise HTTPException(
                    status_code=409,
                    detail=(
                        "Resolve the pending workflow "
                        "or start a new session."
                    ),
                )

            session.request_id = str(uuid4())

            return self.invoke(
                session,
                {
                    "messages": [
                        HumanMessage(
                            content=prompt,
                            id=session.request_id,
                        )
                    ],
                    "request_id": session.request_id,
                    "approvals": {},
                    "approval_requests": [],
                },
            )

    def resolve_approval(
        self,
        session_id: str,
        approval: ApprovalResponse,
    ):

        session = self.get_session(session_id)

        with session.lock:

            view = self.build_view(session)

            pending = view.pending_approval

            if (
                view.status != "awaiting_approval"
                or pending is None
                or pending.approval_id != approval.approval_id
            ):

                raise HTTPException(
                    status_code=409,
                    detail="Invalid or expired approval request.",
                )

            return self.invoke(
                session,
                Command(
                    resume=approval.model_dump(mode="json")
                ),
            )

    def get_approval_outcomes(
        self,
        request_id: str | None,
    ) -> list[RecordedApproval]:

        if request_id is None:
            return []

        with get_connection(self.db_path) as conn:

            rows = conn.execute(
                """
                SELECT approval_id,
                       tool_call_id,
                       tool_name,
                       arguments,
                       decision,
                       result
                FROM approval_executions
                WHERE request_id = ?
                ORDER BY rowid
                """,
                (request_id,),
            ).fetchall()

        outcomes = []

        for row in rows:

            result = json.loads(row["result"])

            outcomes.append(
                RecordedApproval(
                    approval_id=row["approval_id"],
                    tool_call_id=row["tool_call_id"],
                    tool_name=row["tool_name"],
                    arguments=json.loads(row["arguments"]),
                    decision=row["decision"],
                    status=result["status"],
                    executed=result["executed"],
                )
            )

        return outcomes
