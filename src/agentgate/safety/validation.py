def validate_arguments(tool, arguments: dict) -> dict:

    if not isinstance(arguments, dict):
        raise ValueError("Arguments must be an object.")

    schema = tool.get_input_schema()

    unexpected = (
        set(arguments) - set(schema.model_fields)
    )

    if unexpected:
        raise ValueError("Unexpected arguments.")

    return schema.model_validate(
        arguments,
        strict=True,
    ).model_dump()