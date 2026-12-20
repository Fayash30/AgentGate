from agentgate.llm.factory import create_llm
from agentgate.agents.planning import Planner
from agentgate.agents.planning import PlanningError

def main():

    planner = Planner(create_llm())

    print("\nAgentGate — Planner Playground")
    print("Type 'exit' to quit.\n")

    while True:

        objective = input("Objective: ").strip()

        if objective.lower() in {"exit", "quit"}:
            break

        if not objective:
            continue

        try:

            plan = planner.create_plan(objective)
            print(f"\nDecision: {plan.action.upper()}")

            if plan.action != "execute":

                print(f"AgentGate: {plan.response}\n")
                continue
            print("\nGenerated plan:")

            for index, step in enumerate(
                plan.steps,
                start=1,
            ):

                print(f"  {index}. {step.description}")
                print(f"     Tool: {step.tool_name}")

            print()
        except PlanningError as exc:

            print(f"\n[PLANNING FAILURE] {exc}")
            print("No operations were executed.\n")
            
        except Exception as exc:

            print(
                f"\nPlanning failed: "
                f"{type(exc).__name__}"
            )

            print(f"Details: {exc}\n")


if __name__ == "__main__":
    main()