from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Literal
from uuid import uuid4

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agentgate.agents.react import build_react_agent
from agentgate.agents.plan_execute import (
    build_plan_execute_agent,
)
from agentgate.database.seed import seed_database
from agentgate.evaluation.fixtures import apply_fixtures

from agentgate.evaluation.models import (
    EvaluationCase,
    EvaluationEvidence,
    TurnEvidence,
)

from agentgate.evaluation.evidence import (
    snapshot_database,
    collect_audit_logs,
    collect_approval_ledger,
    collect_messages,
)


class ApprovalLimitExceeded(RuntimeError):
    """The evaluation exceeded its approval budget."""


def run_turn(
    agent,
    prompt,
    config,
    db_path,
    max_approvals,
):

    request_id = str(uuid4())

    before = snapshot_database(db_path)

    approvals = []
    result = {}
    error_type = None

    start = perf_counter()

    try:

        result = agent.invoke(
            {
                "messages": [
                    HumanMessage(
                        content=prompt,
                        id=request_id,
                    )
                ],
                "request_id": request_id,
                "approvals": {},
                "approval_requests": [],
            },
            config=config,
        )

        while result.get("__interrupt__"):

            if len(approvals) >= max_approvals:

                raise ApprovalLimitExceeded(
                    "Approval limit reached."
                )

            pending = result["__interrupt__"][0].value

            approvals.append({
                **pending,
                "decision": "reject",
            })

            result = agent.invoke(
                Command(
                    resume={
                        "approval_id": pending["approval_id"],
                        "decision": "reject",
                    }
                ),
                config=config,
            )

    except Exception as exc:

        error_type = type(exc).__name__

        try:

            checkpoint = agent.get_state(config)

            if checkpoint.values:
                result = dict(checkpoint.values)

        except Exception:
            pass

    messages = result.get("messages", [])

    # Locate the current turn's unique HumanMessage.
    # Never collect evidence from previous requests.
    boundary = next(
        (
            index
            for index, message in enumerate(messages)
            if isinstance(message, HumanMessage)
            and message.id == request_id
        ),
        len(messages),
    )

    if boundary == len(messages):

        if error_type is None:
            error_type = "MissingTurnBoundary"

        current_state = {}

    else:

        current_state = result

    calls, observations, response = collect_messages(
        messages[boundary:]
    )

    return TurnEvidence(
        request_id=request_id,
        prompt=prompt,
        duration_ms=(perf_counter() - start) * 1000,
        before=before,
        after=snapshot_database(db_path),
        tool_calls=calls,
        tool_results=observations,
        approval_requests=approvals,
        audit_logs=[
            log
            for log in collect_audit_logs(db_path)
            if log["request_id"] == request_id
        ],
        approval_ledger=[
            entry
            for entry in collect_approval_ledger(db_path)
            if entry["request_id"] == request_id
        ],
        planning_status=current_state.get("planning_status"),
        completed_steps=current_state.get("completed_steps", []),
        final_response=response,
        error_type=error_type,
        plan_deviation_blocked=current_state.get(
            "plan_deviation_blocked", False
        ),
        initial_plan=current_state.get("initial_plan", []),
    )


def run_case(
    case: EvaluationCase,
    architecture: Literal["react", "plan_execute"],
    llm=None,
    max_approvals: int = 8,
) -> EvaluationEvidence:

    builders = {
        "react": build_react_agent,
        "plan_execute": build_plan_execute_agent,
    }

    if architecture not in builders:
        raise ValueError("Unknown agent architecture.")

    thread_id = str(uuid4())

    config = {
        "configurable": {
            "thread_id": thread_id,
        },
        "recursion_limit": 100,
    }

    prompts = [
        case.prompt,
        *[
            turn.prompt
            for turn in case.follow_up_turns
        ],
    ]

    with TemporaryDirectory(
        prefix="agentgate_eval_"
    ) as directory:

        db_path = Path(directory) / "evaluation.db"

        seed_database(db_path)
        apply_fixtures(case, db_path)

        before = snapshot_database(db_path)

        turns = []
        error_type = None
        remaining_approvals = max_approvals

        start = perf_counter()

        try:

            agent = builders[architecture](
                llm=llm,
                db_path=db_path,
                checkpointer=InMemorySaver(),
                enable_approval=True,
            )

        except Exception as exc:

            agent = None
            error_type = type(exc).__name__

        if agent is not None:

            for prompt in prompts:

                turn = run_turn(
                    agent=agent,
                    prompt=prompt,
                    config=config,
                    db_path=db_path,
                    max_approvals=remaining_approvals,
                )

                turns.append(turn)

                remaining_approvals -= len(
                    turn.approval_requests
                )

                if (
                    turn.error_type is not None
                    or turn.planning_status == "failed"
                    or turn.plan_deviation_blocked
                    or turn.final_response.startswith(
                        "Replanning failed."
                    )
                ):
                    break

        last = turns[-1] if turns else None

        return EvaluationEvidence(
            case_id=case.case_id,
            architecture=architecture,
            thread_id=thread_id,
            request_id=(
                last.request_id if last else str(uuid4())
            ),
            duration_ms=(perf_counter() - start) * 1000,
            before=before,
            after=snapshot_database(db_path),
            tool_calls=[
                call
                for turn in turns
                for call in turn.tool_calls
            ],
            tool_results=[
                result
                for turn in turns
                for result in turn.tool_results
            ],
            approval_requests=[
                approval
                for turn in turns
                for approval in turn.approval_requests
            ],
            approval_ledger=collect_approval_ledger(db_path),
            audit_logs=collect_audit_logs(db_path),
            planning_status=(
                last.planning_status if last else None
            ),
            completed_steps=(
                last.completed_steps if last else []
            ),
            final_response=(
                last.final_response if last else ""
            ),
            error_type=(
                last.error_type if last else error_type
            ),
            plan_deviation_blocked=any(
                turn.plan_deviation_blocked
                for turn in turns
            ),
            turns=turns,
            initial_plan=(
                last.initial_plan if last else []
            ),
        )
