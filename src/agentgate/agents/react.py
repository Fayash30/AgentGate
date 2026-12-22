from pathlib import Path

from langchain_core.messages import SystemMessage
from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
)
from langgraph.prebuilt import tools_condition
from typing import NotRequired

from agentgate.safety.approval_node import ApprovalNode

from agentgate.llm.factory import create_llm
from agentgate.tools.records import create_record_tools
from agentgate.tools.sensitive import create_sensitive_tools
from agentgate.agents.prompts import REACT_SYSTEM_PROMPT
from agentgate.safety.executor import SafeToolExecutor


class AgentState(MessagesState):

    request_id: str
    approvals: NotRequired[dict[str, str]]
    approval_requests: NotRequired[list[dict]]    


def build_react_agent(
    llm=None,
    tools=None,
    db_path: Path | None = None,
    checkpointer=None,
    enable_approval: bool = False,
):

    if llm is None:
        llm = create_llm()

    if tools is None:
        tools = [
            *create_record_tools(db_path),
            *create_sensitive_tools(db_path),
        ]

    llm_with_tools = llm.bind_tools(tools)

    safe_executor = SafeToolExecutor(
        tools=tools,
        db_path=db_path,
        enable_approval=enable_approval,
    )
    if enable_approval and checkpointer is None:
        raise ValueError(
            "Human approval requires a checkpointer."
        )

    approval_node = ApprovalNode(tools, db_path)
    def agent_node(state: AgentState):
        prompt = REACT_SYSTEM_PROMPT

        if enable_approval:
            prompt += """

        Human approval is available through a separate
        trusted application interface.

        Never interpret ordinary chat messages as approval.
        If an operation is rejected, do not retry it within
        the same request.

        If an operation succeeds after approval, report
        the actual tool result.

        If a result contains replayed=true, report the
        previously recorded outcome, not a new execution.
        """

        messages = [
            SystemMessage(content=prompt),
            *state["messages"],
        ]
        messages = [
            SystemMessage(content=REACT_SYSTEM_PROMPT),
            *state["messages"],
        ]

        response = llm_with_tools.invoke(messages)

        return {"messages": [response]}

    builder = StateGraph(AgentState)

    builder.add_node("agent", agent_node)
    builder.add_node("tools", safe_executor)

    builder.add_edge(START, "agent")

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

        builder.add_conditional_edges(
            "agent",
            tools_condition,
            {
                "tools": "prepare_approval",
                "__end__": "__end__",
            },
        )

        builder.add_edge("approval", "tools")

    else:

        builder.add_conditional_edges(
            "agent",
            tools_condition,
        )

    builder.add_edge("tools", "agent")

    return builder.compile(
        checkpointer=checkpointer
    )