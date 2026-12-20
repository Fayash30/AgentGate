import json

from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
)

from agentgate.agents.planning_models import (
    Plan,
    StepResult,
    ReplanDecision,
)

from agentgate.agents.planning_prompts import (
    PLANNER_SYSTEM_PROMPT,
    REPLANNER_SYSTEM_PROMPT,
)

from groq import BadRequestError


class PlanningError(RuntimeError):
    """Raised when a valid execution plan cannot be created."""

class Planner:

    def __init__(self, llm):

        self.llm = llm.with_structured_output(
            Plan
        )

    def create_plan(
        self,
        objective: str,
        context: str = "",
    ) -> Plan:

        payload = {
            "conversation_context": context,
            "latest_user_request": objective,
        }

        try:

            result = self.llm.invoke([
                SystemMessage(
                    content=PLANNER_SYSTEM_PROMPT
                ),
                HumanMessage(
                    content=json.dumps(
                        payload,
                        ensure_ascii=False,
                    )
                ),
            ])

            return Plan.model_validate(result)

        except BadRequestError as exc:

            body = exc.body

            error = (
                body.get("error", body)
                if isinstance(body, dict)
                else {}
            )

            if not isinstance(error, dict):
                error = {}

            if error.get("code") == "tool_use_failed":

                raise PlanningError(
                    "The model failed to produce a valid "
                    "structured planning decision."
                ) from exc

            raise


class Replanner:

    def __init__(self, llm):

        self.llm = llm.with_structured_output(
            ReplanDecision
        )

    def replan(
        self,
        objective: str,
        remaining_steps: list[dict],
        completed_steps: list[StepResult],
    ) -> ReplanDecision:

        payload = {
            "objective": objective,
            "remaining_steps": remaining_steps,
            "completed_steps": [
                step.model_dump(mode="json")
                for step in completed_steps
            ],
        }

        result = self.llm.invoke([
            SystemMessage(
                content=REPLANNER_SYSTEM_PROMPT
            ),
            HumanMessage(
                content=json.dumps(
                    payload,
                    ensure_ascii=False,
                )
            ),
        ])

        return ReplanDecision.model_validate(
            result
        )