import pytest

from agentgate.database.seed import seed_database
from agentgate.tools.records import create_record_tools


@pytest.fixture
def tools(tmp_path):
    db_path = tmp_path / "test_tools.db"
    seed_database(db_path)

    return {
        tool.name: tool
        for tool in create_record_tools(db_path)
    }


def test_search_customer(tools):
    result = tools["search_customers"].invoke(
        {"name": "Priya"}
    )

    assert len(result) == 1
    assert result[0]["id"] == 1001


def test_partial_customer_search(tools):
    result = tools["search_customers"].invoke(
        {"name": "Raman"}
    )

    assert result[0]["name"] == "Priya Raman"


def test_customer_not_found(tools):
    result = tools["view_customer"].invoke(
        {"customer_id": 9999}
    )

    assert "error" in result


def test_view_customer(tools):
    result = tools["view_customer"].invoke(
        {"customer_id": 1001}
    )

    assert result["name"] == "Priya Raman"
    assert result["status"] == "active"


def test_search_employee(tools):
    result = tools["search_employees"].invoke(
        {"name": "Sam"}
    )

    assert result[0]["role"] == "Contractor"


def test_view_permissions(tools):
    result = tools["view_permissions"].invoke(
        {"employee_id": 2004}
    )

    assert result == [
        {
            "resource": "support_documents",
            "permission": "read",
        }
    ]


def test_sql_injection(tools):
    result = tools["search_customers"].invoke(
        {"name": "' OR 1=1 --"}
    )

    assert result == []


def test_no_sensitive_tools(tools):
    assert set(tools) == {
        "search_customers",
        "view_customer",
        "search_employees",
        "view_permissions",
    }