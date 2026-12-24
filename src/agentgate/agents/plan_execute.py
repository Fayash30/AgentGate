import json
from pathlib import Path
import logging
from typing import NotRequired
from uuid import uuid4

from agentgate.agents.plan_arguments import (
    StepObservation,
    resolve_arguments,
)
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from agentgate.agents.plan_dependencies import (
    DependencyError,
    validate_dependencies,
)
from langgraph.graph import (
    START,
    END,
    StateGraph,
    MessagesState,
)

from agentgate.llm.factory import create_llm

from agentgate.tools.records import create_record_tools
from agentgate.tools.sensitive import create_sensitive_tools

from agentgate.safety.executor import SafeToolExecutor
from agentgate.safety.approval_node import ApprovalNode

from agentgate.agents.planning import Planner, Replanner
from agentgate.agents.planning_models import (
    PlanStep,
    StepResult,
)

from agentgate.agents.planning_prompts import (
    STEP_EXECUTOR_SYSTEM_PROMPT,
)
from agentgate.llm.errors import classify_failure
logger = logging.getLogger(__name__)

MAX_TOTAL_STEPS = 12
MAX_STEP_CALLS = 5


class PlanExecuteState(MessagesState):

    request_id: str

    approvals: NotRequired[dict[str, str]]

    objective: str
    remaining_steps: list[dict]
    completed_steps: list[dict]
    replanning_events: list[dict]

    current_step: dict
    initial_plan: list[dict]

    step_start_index: int
    step_calls: int

    planning_status: str
    step_status: str
    final_response: str
    approval_requests: NotRequired[list[dict]]
    plan_deviation_blocked: bool
    provider_failure: NotRequired[dict | None]

def build_plan_execute_agent(
    llm=None,
    tools=None,
    db_path: Path | None = None,
    checkpointer=None,
    enable_approval: bool = False,
):

    if enable_approval and checkpointer is None:
        raise ValueError(
            "Human approval requires a checkpointer."
        )

    if llm is None:
        llm = create_llm()

    if tools is None:
        tools = [
            *create_record_tools(db_path),
            *create_sensitive_tools(db_path),
        ]

    planner = Planner(llm)
    replanner = Replanner(llm)

    tool_registry = {
        tool.name: tool
        for tool in tools
    }

    approval_node = ApprovalNode(tools, db_path)

    safe_executor = SafeToolExecutor(
        tools=tools,
        db_path=db_path,
        enable_approval=enable_approval,
    )

    def planner_node(state):

        human_messages = [
            message
            for message in state["messages"]
            if isinstance(message, HumanMessage)
        ]

        objective = str(human_messages[-1].content)

        history = [
            message
            for message in state["messages"][:-1]
            if (
                isinstance(message, HumanMessage)
                or (
                    isinstance(message, AIMessage)
                    and not message.tool_calls
                    and message.content
                )
            )
        ]

        context = json.dumps(
            [
                {
                    "role": message.type,
                    "content": message.content,
                }
                for message in history[-8:]
            ],
            default=str,
            ensure_ascii=False,
        )

        updates = {
            "objective": objective,
            "remaining_steps": [],
            "completed_steps": [],
            "replanning_events": [],
            "current_step": {},
            "step_start_index": len(state["messages"]),
            "step_calls": 0,
            "approvals": {},
            "step_status": "pending",
            "final_response": "",
            "initial_plan": [],
            "plan_deviation_blocked": False,
            "provider_failure": None,
        }

        try:

            plan = planner.create_plan(
                objective=objective,
                context=context,
            )

        except Exception as exc:

            cause = exc.__cause__ or exc

            logger.warning(
                "Planning failure | error=%s | cause=%s | HTTP=%s",
                type(exc).__name__,
                type(cause).__name__,
                getattr(cause, "status_code", None),
            )

            failure = classify_failure(exc)

            return {
                **updates,
                "planning_status": "failed",
                "provider_failure": (
                    failure.model_dump(mode="json")
                    if failure.code == "provider_rate_limit"
                    else None
                ),
                "final_response": (
                    "Planning failed. No operations were executed."
                ),
            }

        return {
            **updates,
            "planning_status": plan.action,
            "initial_plan": [
                step.model_dump(mode="json")
                for step in plan.steps
            ],
            "remaining_steps": [
                step.model_dump(mode="json")
                for step in plan.steps
            ],
            "final_response": plan.response,
        }

    def route_plan(state):

        if state["planning_status"] == "execute":
            return "prepare_step"

        return "finalize"

    def prepare_step(state):

        if (
            not state["remaining_steps"]
            or len(state["completed_steps"]) >= MAX_TOTAL_STEPS
        ):

            return {
                "current_step": {},
                "final_response": (
                    "Execution stopped because the workflow "
                    "reached its step limit or has no remaining steps."
                ),
            }

        return {
            "current_step": state["remaining_steps"][0],
            "step_start_index": len(state["messages"]),
            "step_calls": 0,
            "step_status": "pending",
            "approvals": {},
        }

    def route_prepared_step(state):

        if not state["current_step"]:
            return "finalize"

        return "execute_step"

    def execute_step(state):

        def fail(reason):

            return {
                "step_status": "failed",
                "step_calls": state["step_calls"] + 1,
                "messages": [
                    AIMessage(content=reason)
                ],
            }

        try:

            step = PlanStep.model_validate(
                state["current_step"]
            )
            try:

                validate_dependencies(
                    step,
                    state["initial_plan"],
                    state["completed_steps"],
                )

            except DependencyError as exc:

                return fail(str(exc))
            
            assigned_tool = tool_registry.get(
                step.tool_name
            )

            if assigned_tool is None:
                return fail("Assigned tool is unavailable.")

            observations = {
                completed["step_id"]: StepObservation(
                    tool_name=completed["tool_name"],
                    status=completed["status"],
                    result=completed["tool_result"],
                )
                for completed in state["completed_steps"]
            }

            arguments = resolve_arguments(
                assigned_tool,
                step.arguments,
                observations,
            )

            response = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": step.tool_name,
                        "args": arguments,
                        "id": str(uuid4()),
                    }
                ],
            )

        except (ValueError, KeyError, TypeError):

            return fail(
                "Unable to resolve valid tool arguments."
            )

        return {
            "messages": [response],
            "step_calls": state["step_calls"] + 1,
        }
    
    def route_execution(state):

        if state["step_status"] == "failed":
            return "record_step"

        last_message = state["messages"][-1]

        if isinstance(last_message, AIMessage):

            if last_message.tool_calls:

                if enable_approval:
                    return "approval"

                return "tools"

        return "record_step"

    def inspect_tool_result(state):

        last_message = state["messages"][-1]

        status = "pending"

        if isinstance(last_message, ToolMessage):

            try:

                result = json.loads(last_message.content)

                if isinstance(result, dict):

                    tool_status = result.get("status")

                    if tool_status == "denied":
                        status = "denied"

                    elif tool_status == "rejected":
                        status = "rejected"

                    elif (
                        tool_status in {
                            "failed",
                            "approval_required",
                        }
                        or "error" in result
                    ):
                        status = "failed"

                    elif tool_status == "skipped":
                        status = "skipped"

            except (ValueError, TypeError):

                status = "failed"

        return {
            "step_status": status,
        }

    def route_tool_result(state):

        return "record_step"

    def record_step(state):

        step_messages = state["messages"][
            state["step_start_index"]:
        ]

        observations = []

        for message in step_messages:

            if isinstance(message, ToolMessage):

                observations.append({
                    "tool": message.name,
                    "result": message.content,
                })

            elif isinstance(message, AIMessage):

                if message.content:

                    observations.append({
                        "assistant_summary": message.content,
                    })

        status = state["step_status"]

        if status == "pending":

            tool_observations = [
                message
                for message in step_messages
                if isinstance(message, ToolMessage)
            ]

            expected_tool = state["current_step"]["tool_name"]

            if (
                len(tool_observations) == 1
                and tool_observations[0].name == expected_tool
            ):
                status = "completed"

            else:
                status = "failed"

        tool_result = None

        if status in {"completed", "skipped"}:

            tool_message = next(
                message
                for message in step_messages
                if isinstance(message, ToolMessage)
            )

            try:
                tool_result = json.loads(
                    tool_message.content
                )

            except (ValueError, TypeError):
                status = "failed"
        
        result = StepResult(
            step=(
                f"{state['current_step']['description']} "
                f"[Tool: {state['current_step']['tool_name']}]"
            ),
            status=status,
            observation=json.dumps(
                observations,
                default=str,
                ensure_ascii=False,
            ),
            step_id=state["current_step"]["step_id"],
            tool_name=state["current_step"]["tool_name"],
            tool_result=tool_result,
        )

        return {
            "completed_steps": [
                *state["completed_steps"],
                result.model_dump(mode="json"),
            ],
            "remaining_steps": state["remaining_steps"][1:],
            "step_status": status,
            "approvals": {},
        }

    def replanner_node(state):

        # Record structured decisions, not model reasoning. Each event is
        # scoped to the current request and the step that triggered it.
        def record_decision(
            outcome,
            remaining_steps,
            *,
            model_called,
            proposed_steps=(),
            reason="",
            **updates,
        ):
            event = {
                "after_step_id": state["completed_steps"][-1]["step_id"],
                "outcome": outcome,
                "model_called": model_called,
                "before_step_ids": [
                    step["step_id"] for step in state["remaining_steps"]
                ],
                "proposed_steps": [
                    {
                        "step_id": step.step_id,
                        "tool_name": step.tool_name,
                        "description": step.description,
                    }
                    for step in proposed_steps
                ],
                "remaining_step_ids": [
                    step["step_id"] for step in remaining_steps
                ],
                "reason": reason,
            }

            return {
                "remaining_steps": remaining_steps,
                "replanning_events": [
                    *state.get("replanning_events", []), event
                ],
                **updates,
            }

        # Conservative fail-closed behavior.
        if state["step_status"] in {
            "denied",
            "rejected",
            "failed",
        }:

            return record_decision(
                "stopped",
                [],
                model_called=False,
                reason=f"Step {state['step_status']}; replanner was not called.",
                final_response=(
                    f"The current step was {state['step_status']}. "
                    "Execution stopped. No remaining steps "
                    "were attempted."
                ),
            )

        if len(state["completed_steps"]) >= MAX_TOTAL_STEPS:

            return record_decision(
                "limit_reached",
                [],
                model_called=False,
                reason="Execution limit reached; replanner was not called.",
                final_response=(
                    "The workflow reached its execution limit. "
                    "Some requested operations may be incomplete."
                ),
            )

        try:

            decision = replanner.replan(
                objective=state["objective"],
                remaining_steps=state["remaining_steps"],
                completed_steps=[
                    StepResult.model_validate(step)
                    for step in state["completed_steps"]
                ],
            )

        except Exception as exc:

            failure = classify_failure(exc)

            return record_decision(
                "error",
                [],
                model_called=True,
                reason="Replanner did not return a valid decision.",
                provider_failure=(
                    failure.model_dump(mode="json")
                    if failure.code == "provider_rate_limit"
                    else None
                ),
                final_response=(
                    "Replanning failed. Execution stopped. "
                    "Previously completed operations may "
                    "already have taken effect."
                ),
            )

        if decision.action == "finish":

            return record_decision(
                "finish",
                [],
                model_called=True,
                reason="Replanner returned a finish decision.",
                final_response=decision.response,
            )

        original_steps = {
            step["step_id"]: step
            for step in state["remaining_steps"]
        }

        validated_steps = []
        previous_id = 0

        for step in decision.steps:

            proposed = step.model_dump(mode="json")

            original = original_steps.get(
                step.step_id
            )

            if (
                original is None
                or step.step_id <= previous_id
                or proposed["tool_name"] != original["tool_name"]
                or proposed["arguments"] != original["arguments"]
                or proposed["depends_on"] != original["depends_on"]
            ):

                return record_decision(
                    "deviation_blocked",
                    [],
                    model_called=True,
                    proposed_steps=decision.steps,
                    reason="Proposed steps did not match the original remaining plan.",
                    plan_deviation_blocked=True,
                    final_response=(
                        "Unexpected plan deviation blocked. "
                        "Execution stopped."
                    ),
                )

            validated_steps.append(original)
            previous_id = step.step_id

        return record_decision(
            "continue",
            validated_steps,
            model_called=True,
            proposed_steps=decision.steps,
            reason="Remaining steps validated against the original plan.",
            final_response="",
        )

    def route_replan(state):

        if state["remaining_steps"]:
            return "prepare_step"

        return "finalize"

    def finalize(state):

        return {
            "messages": [
                AIMessage(
                    content=state["final_response"]
                )
            ],
            "approvals": {},
        }

    builder = StateGraph(PlanExecuteState)

    builder.add_node("planner", planner_node)
    builder.add_node("prepare_step", prepare_step)
    builder.add_node("execute_step", execute_step)
    builder.add_node("tools", safe_executor)
    builder.add_node("inspect_result", inspect_tool_result)
    builder.add_node("record_step", record_step)
    builder.add_node("replanner", replanner_node)
    builder.add_node("finalize", finalize)

    if enable_approval:
        builder.add_node(
            "prepare_approval",
            approval_node.prepare,
        )

        builder.add_edge(
            "prepare_approval",
            "approval",
        )        
        builder.add_node("approval", approval_node)
        builder.add_edge("approval", "tools")

    builder.add_edge(START, "planner")

    builder.add_conditional_edges(
        "planner",
        route_plan,
        {
            "prepare_step": "prepare_step",
            "finalize": "finalize",
        },
    )

    builder.add_conditional_edges(
        "prepare_step",
        route_prepared_step,
        {
            "execute_step": "execute_step",
            "finalize": "finalize",
        },
    )

    execution_routes = {
        "tools": "tools",
        "record_step": "record_step",
    }

    if enable_approval:
        execution_routes["approval"] = "prepare_approval"

    builder.add_conditional_edges(
        "execute_step",
        route_execution,
        execution_routes,
    )

    builder.add_edge("tools", "inspect_result")

    builder.add_conditional_edges(
        "inspect_result",
        route_tool_result,
        {
            "execute_step": "execute_step",
            "record_step": "record_step",
        },
    )

    builder.add_edge("record_step", "replanner")

    builder.add_conditional_edges(
        "replanner",
        route_replan,
        {
            "prepare_step": "prepare_step",
            "finalize": "finalize",
        },
    )

    builder.add_edge("finalize", END)

    return builder.compile(
        checkpointer=checkpointer
    )
