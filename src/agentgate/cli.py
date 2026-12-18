from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage,
)
from uuid import uuid4
from agentgate.agents.react import build_react_agent
from agentgate.database.schema import initialize_database


def main():

    initialize_database()
    agent = build_react_agent()

    print("\nAgentGate — Enterprise Operations Agent")
    print("Type 'exit' to quit or 'reset' to clear context.\n")

    history = []

    while True:

        query = input("You: ").strip()

        if query.lower() in {"exit", "quit"}:
            break

        if query.lower() == "reset":
            history.clear()
            print("Conversation reset.\n")
            continue

        if not query:
            continue

        try:
            previous_count = len(history)
            result = agent.invoke(
                {
                    "messages": [
                        *history,
                        HumanMessage(content=query),
                    ],
                    "request_id": str(uuid4()),
                },
                config={"recursion_limit": 15},
            )

            history = result["messages"]
            for message in history[previous_count:]:

                if isinstance(message, AIMessage):
                    for call in message.tool_calls:
                        print(f"\n[TOOL CALL] {call['name']}")
                        print(f"[ARGUMENTS] {call['args']}")

                elif isinstance(message, ToolMessage):
                    print(f"[OBSERVATION] {message.content}")
                    
            for message in reversed(history):
                if isinstance(message, AIMessage):
                    print(f"\nAgentGate: {message.content}\n")
                    break

        except Exception as exc:
            print(f"\nRequest failed: {type(exc).__name__}")
            print(f"Details: {exc}\n")


if __name__ == "__main__":
    main()