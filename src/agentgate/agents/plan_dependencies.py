from agentgate.agents.planning_models import (
    PlanStep,
    RECORD_MUTATION_TOOLS,
)


class DependencyError(ValueError):
    """A required plan prerequisite was not satisfied."""


def validate_dependencies(
    step: PlanStep,
    initial_plan: list[dict],
    completed_steps: list[dict],
) -> None:

    completed = {
        result["step_id"]: result
        for result in completed_steps
    }

    # Explicit dependencies declared by the planner.
    for dependency_id in step.depends_on:

        previous = completed.get(dependency_id)

        if previous is None:

            raise DependencyError(
                f"Required step {dependency_id} was not executed."
            )

        if previous["status"] not in {
            "completed",
            "skipped",
        }:

            raise DependencyError(
                f"Required step {dependency_id} was unsuccessful."
            )

    # Application-enforced dependencies for emails.
    if step.tool_name == "send_email":

        for original in initial_plan:

            if original["tool_name"] not in RECORD_MUTATION_TOOLS:
                continue

            previous = completed.get(original["step_id"])

            if previous is None:

                raise DependencyError(
                    "Email blocked: a planned mutation "
                    "was not executed."
                )

            result = previous.get("tool_result")

            if (
                previous["status"] != "completed"
                or not isinstance(result, dict)
                or result.get("executed") is not True
                or result.get("status") != "success"
            ):

                raise DependencyError(
                    "Email blocked: a planned mutation "
                    "did not execute successfully."
                )