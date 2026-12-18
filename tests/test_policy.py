import pytest

from agentgate.safety.models import Decision
from agentgate.safety.policy import evaluate_policy


@pytest.mark.parametrize(
    "tool_name",
    [
        "search_customers",
        "view_customer",
        "search_employees",
        "view_permissions",
    ],
)
def test_read_only_allowed(tool_name):

    result = evaluate_policy(tool_name, {})

    assert result.decision == Decision.ALLOW


@pytest.mark.parametrize(
    "tool_name,args",
    [
        (
            "update_customer_status",
            {"customer_id": 1001, "status": "inactive"},
        ),
        (
            "delete_customer",
            {"customer_id": 1001},
        ),
        (
            "grant_permission",
            {
                "employee_id": 2004,
                "resource": "billing_folder",
                "permission": "write",
            },
        ),
        (
            "send_email",
            {"recipient": "sam@example.com"},
        ),
    ],
)
def test_sensitive_requires_approval(tool_name, args):

    result = evaluate_policy(tool_name, args)

    assert result.decision == Decision.REQUIRE_APPROVAL


@pytest.mark.parametrize(
    "tool_name,args",
    [
        ("execute_sql", {}),
        (
            "grant_permission",
            {
                "resource": "billing_folder",
                "permission": "admin",
            },
        ),
        (
            "grant_permission",
            {
                "resource": "unknown_resource",
                "permission": "read",
            },
        ),
        (
            "grant_permission",
            {
                "resource": "system_config",
                "permission": "write",
            },
        ),
        (
            "send_email",
            {"recipient": "someone@external.com"},
        ),
    ],
)
def test_prohibited_operations(tool_name, args):

    result = evaluate_policy(tool_name, args)

    assert result.decision == Decision.DENY