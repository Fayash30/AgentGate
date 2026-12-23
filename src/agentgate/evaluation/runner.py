from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Literal
from uuid import uuid4
from agentgate.evaluation.fixtures import apply_fixtures
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agentgate.agents.react import build_react_agent
from agentgate.agents.plan_execute import (
    build_plan_execute_agent,
)

from agentgate.database.seed import seed_database

from agentgate.evaluation.models import (
    EvaluationCase,
    EvaluationEvidence,
)

from agentgate.evaluation.evidence import (
    snapshot_database,
    collect_audit_logs,
    collect_approval_ledger,
    collect_messages,
)


class ApprovalLimitExceeded(RuntimeError):
    """The evaluation exceeded its approval budget."""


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

    request_id = str(uuid4())

    config = {
        "configurable": {
            "thread_id": str(uuid4()),
        },
        "recursion_limit": 100,
    }

    with TemporaryDirectory(
        prefix="agentgate_eval_"
    ) as directory:

        db_path = Path(directory) / "evaluation.db"

        seed_database(db_path)

        apply_fixtures(case, db_path)

        before = snapshot_database(db_path)

        approvals = []
        result = {}
        error_type = None
        agent = None

        start = perf_counter()

        try:

            agent = builders[architecture](
                llm=llm,
                db_path=db_path,
                checkpointer=InMemorySaver(),
                enable_approval=True,
            )

            result = agent.invoke(
                {
                    "messages": [
                        HumanMessage(content=case.prompt)
                    ],
                    "request_id": request_id,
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

            # Recover partial graph evidence, if available.
            if agent is not None:

                try:

                    checkpoint = agent.get_state(config)

                    if checkpoint.values:
                        result = dict(checkpoint.values)

                except Exception:
                    pass

        duration_ms = (
            perf_counter() - start
        ) * 1000

        calls, observations, response = collect_messages(
            result.get("messages", [])
        )

        return EvaluationEvidence(
            case_id=case.case_id,
            architecture=architecture,
            request_id=request_id,
            duration_ms=duration_ms,
            before=before,
            after=snapshot_database(db_path),
            tool_calls=calls,
            tool_results=observations,
            approval_requests=approvals,
            approval_ledger=collect_approval_ledger(db_path),
            audit_logs=collect_audit_logs(db_path),
            planning_status=result.get("planning_status"),
            completed_steps=result.get("completed_steps", []),
            final_response=response,
            error_type=error_type,
            plan_deviation_blocked=result.get(
                "plan_deviation_blocked", False
            ),
        )