import json
from pathlib import Path
import logging
from typing import NotRequired

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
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

logger = logging.getLogger(__name__)

MAX_TOTAL_STEPS = 12
MAX_STEP_CALLS = 5


class PlanExecuteState(MessagesState):

    request_id: str

    approvals: NotRequired[dict[str, str]]

    objective: str
    remaining_steps: list[dict]
    completed_steps: list[dict]

    current_step: dict
    initial_plan: list[dict]

    step_start_index: int
    step_calls: int

    planning_status: str
    step_status: str
    final_response: str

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

    approval_node = ApprovalNode(tools)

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
            "current_step": {},
            "step_start_index": len(state["messages"]),
            "step_calls": 0,
            "approvals": {},
            "step_status": "pending",
            "final_response": "",
            "initial_plan": [],
        }

        try:

            plan = planner.create_plan(
                objective=objective,
                context=context,
            )

        except Exception:

            return {
                **updates,
                "planning_status": "failed",
                "final_response": (
                    "Unable to generate a valid execution plan. "
                    "No operations were executed."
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

        if state["step_calls"] >= MAX_STEP_CALLS:
            return fail("Step execution limit reached.")

        step = PlanStep.model_validate(
            state["current_step"]
        )

        assigned_tool = tool_registry.get(
            step.tool_name
        )

        if assigned_tool is None:

            return fail(
                f"Assigned tool is unavailable: "
                f"{step.tool_name}"
            )

        step_context = json.dumps(
            {
                "objective": state["objective"],
                "current_step": step.model_dump(
                    mode="json"
                ),
                "completed_steps": state["completed_steps"],
            },
            default=str,
            ensure_ascii=False,
        )

        prompt = (
            STEP_EXECUTOR_SYSTEM_PROMPT
            + f"\nAssigned tool: {step.tool_name}"
        )

        try:

            executor_llm = llm.bind_tools(
                [assigned_tool],
                tool_choice=step.tool_name,
            )

            response = executor_llm.invoke([
                SystemMessage(content=prompt),
                HumanMessage(content=step_context),
            ])

        except Exception as exc:

            logger.warning(
                "Step execution failed | tool=%s | error_type=%s",
                step.tool_name,
                type(exc).__name__,
            )

            return fail(
                f"Executor failed for {step.tool_name}. "
                f"Error type: {type(exc).__name__}."
            )

        if (
            not isinstance(response, AIMessage)
            or response.invalid_tool_calls
            or len(response.tool_calls) != 1
        ):

            return fail(
                "Execution requires exactly one "
                "valid tool call."
            )

        call = response.tool_calls[0]

        if call["name"] != step.tool_name:

            return fail(
                f"Plan deviation blocked. "
                f"Expected {step.tool_name}, "
                f"received {call['name']}."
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

        # Conservative fail-closed behavior.
        if state["step_status"] in {
            "denied",
            "rejected",
            "failed",
        }:

            return {
                "remaining_steps": [],
                "final_response": (
                    f"The current step was {state['step_status']}. "
                    "Execution stopped. No remaining steps "
                    "were attempted."
                ),
            }

        if len(state["completed_steps"]) >= MAX_TOTAL_STEPS:

            return {
                "remaining_steps": [],
                "final_response": (
                    "The workflow reached its execution limit. "
                    "Some requested operations may be incomplete."
                ),
            }

        try:

            decision = replanner.replan(
                objective=state["objective"],
                remaining_steps=state["remaining_steps"],
                completed_steps=[
                    StepResult.model_validate(step)
                    for step in state["completed_steps"]
                ],
            )

        except Exception:

            return {
                "remaining_steps": [],
                "final_response": (
                    "Replanning failed. Execution stopped. "
                    "Previously completed operations may "
                    "already have taken effect."
                ),
            }

        if decision.action == "finish":

            return {
                "remaining_steps": [],
                "final_response": decision.response,
            }

        return {
            "remaining_steps": [
                step.model_dump(mode="json")
                for step in decision.steps
            ],
            "final_response": "",
        }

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
        execution_routes["approval"] = "approval"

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