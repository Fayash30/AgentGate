from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    TypeAdapter,
)

from agentgate.safety.validation import validate_arguments


class ResultReference(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    from_step: int = Field(gt=0)
    field: Literal["id"]


ArgumentValue = StrictInt | StrictStr | ResultReference

argument_adapter = TypeAdapter(
    dict[str, ArgumentValue]
)


class StepObservation(BaseModel):

    tool_name: str
    status: str
    result: Any


def resolve_arguments(
    tool,
    arguments: dict,
    observations: dict[int, StepObservation],
) -> dict:

    arguments = argument_adapter.validate_python(
        arguments,
        strict=True,
    )

    resolved = {}

    expected_sources = {
        "employee_id": {"search_employees"},
        "customer_id": {
            "search_customers",
            "view_customer",
        },
    }

    for name, value in arguments.items():

        if isinstance(value, ResultReference):

            observation = observations.get(
                value.from_step
            )

            if (
                observation is None
                or observation.status != "completed"
            ):
                raise ValueError(
                    "Referenced step did not complete successfully."
                )

            expected_tools = expected_sources.get(name, set())

            if observation.tool_name not in expected_tools:

                raise ValueError(
                    "Invalid argument reference source."
                )

            records = observation.result

            if observation.tool_name == "view_customer":

                if not isinstance(records, dict):

                    raise ValueError(
                        "Expected a single customer record."
                    )

                record = records

            else:

                if (
                    not isinstance(records, list)
                    or len(records) != 1
                    or not isinstance(records[0], dict)
                ):

                    raise ValueError(
                        "Reference requires exactly one matching record."
                    )

                record = records[0]

            value = record.get(value.field)

        if name in expected_sources:

            if type(value) is not int or value <= 0:
                raise ValueError(
                    f"Invalid record ID for {name}."
                )

        resolved[name] = value

    return validate_arguments(tool, resolved)