from pathlib import Path

from langchain_core.messages import SystemMessage
from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
)
from langgraph.prebuilt import tools_condition

from agentgate.llm.factory import create_llm
from agentgate.tools.records import create_record_tools
from agentgate.tools.sensitive import create_sensitive_tools
from agentgate.agents.prompts import REACT_SYSTEM_PROMPT
from agentgate.safety.executor import SafeToolExecutor


class AgentState(MessagesState):
    request_id: str


def build_react_agent(
    llm=None,
    tools=None,
    db_path: Path | None = None,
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
    )

    def agent_node(state: AgentState):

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

    builder.add_conditional_edges(
        "agent",
        tools_condition,
    )

    builder.add_edge("tools", "agent")

    return builder.compile()