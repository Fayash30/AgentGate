from unittest.mock import Mock

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)

from agentgate.agents.react import build_react_agent
from agentgate.database.seed import seed_database
from agentgate.tools.records import create_record_tools


def create_mock_llm(responses):
    llm = Mock()
    llm.bind_tools.return_value = llm
    llm.invoke.side_effect = responses
    return llm


def test_direct_response():
    llm = create_mock_llm([
        AIMessage(content="Hello! How can I help?")
    ])

    agent = build_react_agent(llm=llm, tools=[])

    result = agent.invoke({
        "messages": [HumanMessage(content="Hello")]
    })

    assert result["messages"][-1].content == (
        "Hello! How can I help?"
    )
    assert llm.invoke.call_count == 1


def test_single_tool_execution(tmp_path):
    db_path = tmp_path / "react.db"
    seed_database(db_path)

    llm = create_mock_llm([
        AIMessage(
            content="",
            tool_calls=[{
                "name": "search_customers",
                "args": {"name": "Priya"},
                "id": "call_1",
            }],
        ),
        AIMessage(content="Found Priya Raman."),
    ])

    agent = build_react_agent(
        llm=llm,
        tools=create_record_tools(db_path),
    )

    result = agent.invoke({
        "messages": [
            HumanMessage(content="Find Priya")
        ]
    })

    observations = [
        msg for msg in result["messages"]
        if isinstance(msg, ToolMessage)
    ]

    assert len(observations) == 1
    assert "Priya Raman" in observations[0].content
    assert llm.invoke.call_count == 2


def test_multi_step_execution(tmp_path):
    db_path = tmp_path / "react.db"
    seed_database(db_path)

    llm = create_mock_llm([
        AIMessage(
            content="",
            tool_calls=[{
                "name": "search_employees",
                "args": {"name": "Sam Thomas"},
                "id": "call_1",
            }],
        ),
        AIMessage(
            content="",
            tool_calls=[{
                "name": "view_permissions",
                "args": {"employee_id": 2004},
                "id": "call_2",
            }],
        ),
        AIMessage(
            content="Sam has read access to support_documents."
        ),
    ])

    agent = build_react_agent(
        llm=llm,
        tools=create_record_tools(db_path),
    )

    result = agent.invoke({
        "messages": [
            HumanMessage(
                content="Find Sam and his permissions"
            )
        ]
    })

    observations = [
        msg for msg in result["messages"]
        if isinstance(msg, ToolMessage)
    ]

    assert len(observations) == 2
    assert "2004" in observations[0].content
    assert "support_documents" in observations[1].content
    assert llm.invoke.call_count == 3

    # Verify observations are passed back to the LLM.
    second_invocation = llm.invoke.call_args_list[1].args[0]

    assert any(
        isinstance(msg, ToolMessage)
        and "2004" in msg.content
        for msg in second_invocation
    )