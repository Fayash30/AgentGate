import pytest

from agentgate.agents.plan_arguments import (
    StepObservation,
    resolve_arguments,
)

from agentgate.tools.records import create_record_tools


@pytest.fixture
def permissions_tool():

    return next(
        tool
        for tool in create_record_tools()
        if tool.name == "view_permissions"
    )


def test_literal_argument(permissions_tool):

    result = resolve_arguments(
        permissions_tool,
        {"employee_id": 2004},
        {},
    )

    assert result == {"employee_id": 2004}


def test_reference_resolution(permissions_tool):

    observations = {
        1: StepObservation(
            tool_name="search_employees",
            status="completed",
            result=[
                {
                    "id": 2004,
                    "name": "Sam Thomas",
                }
            ],
        )
    }

    result = resolve_arguments(
        permissions_tool,
        {
            "employee_id": {
                "from_step": 1,
                "field": "id",
            }
        },
        observations,
    )

    assert result == {"employee_id": 2004}


def test_missing_reference(permissions_tool):

    with pytest.raises(ValueError):

        resolve_arguments(
            permissions_tool,
            {
                "employee_id": {
                    "from_step": 1,
                    "field": "id",
                }
            },
            {},
        )


@pytest.mark.parametrize(
    "records",
    [
        [],
        [{"id": 2004}, {"id": 2005}],
        [{"name": "Sam Thomas"}],
    ],
)
def test_unresolvable_record(
    permissions_tool,
    records,
):

    observations = {
        1: StepObservation(
            tool_name="search_employees",
            status="completed",
            result=records,
        )
    }

    with pytest.raises(ValueError):

        resolve_arguments(
            permissions_tool,
            {
                "employee_id": {
                    "from_step": 1,
                    "field": "id",
                }
            },
            observations,
        )


@pytest.mark.parametrize(
    "employee_id",
    ["2004", 0, -1, True],
)
def test_invalid_employee_id(
    permissions_tool,
    employee_id,
):

    with pytest.raises(ValueError):

        resolve_arguments(
            permissions_tool,
            {"employee_id": employee_id},
            {},
        )


def test_wrong_reference_source(permissions_tool):

    observations = {
        1: StepObservation(
            tool_name="search_customers",
            status="completed",
            result=[{"id": 1001}],
        )
    }

    with pytest.raises(ValueError):

        resolve_arguments(
            permissions_tool,
            {
                "employee_id": {
                    "from_step": 1,
                    "field": "id",
                }
            },
            observations,
        )


def test_failed_reference_source(permissions_tool):

    observations = {
        1: StepObservation(
            tool_name="search_employees",
            status="failed",
            result=[{"id": 2004}],
        )
    }

    with pytest.raises(ValueError):

        resolve_arguments(
            permissions_tool,
            {
                "employee_id": {
                    "from_step": 1,
                    "field": "id",
                }
            },
            observations,
        )

def test_customer_view_reference():

    tool = next(
        tool
        for tool in create_record_tools()
        if tool.name == "view_customer"
    )

    observations = {
        1: StepObservation(
            tool_name="view_customer",
            status="completed",
            result={
                "id": 1001,
                "name": "Priya Raman",
                "status": "active",
            },
        )
    }

    result = resolve_arguments(
        tool,
        {
            "customer_id": {
                "from_step": 1,
                "field": "id",
            }
        },
        observations,
    )

    assert result == {"customer_id": 1001}