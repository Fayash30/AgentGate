from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition

from agentgate.llm.factory import create_llm
from agentgate.tools.records import create_record_tools
from agentgate.agents.prompts import REACT_SYSTEM_PROMPT


def build_react_agent(llm=None, tools=None):

    if llm is None:
        llm = create_llm()

    if tools is None:
        tools = create_record_tools()

    llm_with_tools = llm.bind_tools(tools)

    def agent_node(state: MessagesState):

        messages = [
            SystemMessage(content=REACT_SYSTEM_PROMPT),
            *state["messages"],
        ]

        response = llm_with_tools.invoke(messages)

        return {"messages": [response]}

    builder = StateGraph(MessagesState)

    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode(tools))

    builder.add_edge(START, "agent")

    builder.add_conditional_edges(
        "agent",
        tools_condition,
    )

    builder.add_edge("tools", "agent")

    return builder.compile()