import argparse
import json
from pathlib import Path
from uuid import uuid4

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage,
)
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from agentgate.agents.react import build_react_agent
from agentgate.database.schema import initialize_database
from agentgate.config import settings


def collect_approval(pending: dict) -> dict:

    print("\n" + "=" * 55)
    print("HUMAN APPROVAL REQUIRED")
    print("=" * 55)

    print(f"Tool: {pending['tool_name']}")
    print(f"Risk: {pending['risk'].upper()}")
    print(f"Reason: {pending['reason']}")

    print("\nArguments:")
    print(json.dumps(
        pending["arguments"],
        indent=2,
    ))

    print(f"\nApproval ID: {pending['approval_id']}")

    while True:

        choice = input(
            "\n[A]pprove / [R]eject: "
        ).strip().lower()

        if choice in {"a", "approve"}:
            decision = "approve"
            break

        if choice in {"r", "reject"}:
            decision = "reject"
            break

        print("Invalid selection.")

    return {
        "approval_id": pending["approval_id"],
        "decision": decision,
    }


def resolve_interrupts(agent, result, config):

    while result.get("__interrupt__"):

        pending = result["__interrupt__"][0].value

        response = collect_approval(pending)

        result = agent.invoke(
            Command(resume=response),
            config=config,
        )

    return result


def show_messages(messages):

    for message in messages:

        if isinstance(message, AIMessage):

            for call in message.tool_calls:

                print(f"\n[TOOL CALL] {call['name']}")
                print(f"[ARGUMENTS] {call['args']}")

            if message.content and not message.tool_calls:
                print(f"\nAgentGate: {message.content}\n")

        elif isinstance(message, ToolMessage):

            print(f"[OBSERVATION] {message.content}")


def make_config(thread_id):

    return {
        "configurable": {
            "thread_id": thread_id,
        },
        "recursion_limit": 25,
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--thread",
        default="local-demo",
    )

    args = parser.parse_args()

    initialize_database()

    checkpoint_path = (
        Path(settings.resolved_database_path).parent
        / "checkpoints.db"
    )

    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    config = make_config(args.thread)

    with SqliteSaver.from_conn_string(
        str(checkpoint_path)
    ) as checkpointer:

        agent = build_react_agent(
            checkpointer=checkpointer,
            enable_approval=True,
        )

        print("\nAgentGate — Safety-Gated Operations Agent")
        print(f"Thread: {args.thread}")
        print("Type 'exit' or 'reset'.\n")

        # Recover an interrupted workflow after restart.
        snapshot = agent.get_state(config)

        pending_interrupts = [
            item
            for task in snapshot.tasks
            for item in task.interrupts
        ]

        if pending_interrupts:

            print("Recovering pending approval...")

            previous_count = len(
                snapshot.values.get("messages", [])
            )

            result = resolve_interrupts(
                agent,
                {"__interrupt__": pending_interrupts},
                config,
            )

            show_messages(
                result["messages"][previous_count:]
            )

        elif snapshot.next:

            print(
                "Unfinished execution detected. "
                "Resume using a new invocation only "
                "after inspecting the execution ledger."
            )

            return

        while True:

            query = input("You: ").strip()

            if query.lower() in {"exit", "quit"}:
                break

            if query.lower() == "reset":

                thread_id = str(uuid4())
                config = make_config(thread_id)

                print(f"New thread: {thread_id}")
                continue

            if not query:
                continue

            try:

                snapshot = agent.get_state(config)

                if snapshot.next:
                    print(
                        "Workflow is unfinished. "
                        "Restart with this thread to recover."
                    )
                    break

                previous_count = len(
                    snapshot.values.get("messages", [])
                )

                result = agent.invoke(
                    {
                        "messages": [
                            HumanMessage(content=query)
                        ],
                        "request_id": str(uuid4()),
                        "approvals": {},
                    },
                    config=config,
                )

                result = resolve_interrupts(
                    agent,
                    result,
                    config,
                )

                show_messages(
                    result["messages"][previous_count:]
                )

            except Exception as exc:

                print(
                    f"Request failed: "
                    f"{type(exc).__name__}"
                )

                print(
                    "Restart the same thread "
                    "before submitting another request."
                )

                break


if __name__ == "__main__":
    main()