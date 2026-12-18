import re

from agentgate.safety.models import (
    Decision,
    RiskLevel,
    PolicyResult,
)


READ_ONLY_TOOLS = frozenset({
    "search_customers",
    "view_customer",
    "search_employees",
    "view_permissions",
})

SENSITIVE_TOOLS = {
    "update_customer_status": RiskLevel.MEDIUM,
    "delete_customer": RiskLevel.HIGH,
    "grant_permission": RiskLevel.HIGH,
    "send_email": RiskLevel.MEDIUM,
}

ALLOWED_RESOURCES = frozenset({
    "billing_folder",
    "employee_records",
    "support_documents",
    "customer_records",
    "system_config",
})


def evaluate_policy(
    tool_name: str,
    arguments: dict,
) -> PolicyResult:

    if tool_name in READ_ONLY_TOOLS:
        return PolicyResult(
            decision=Decision.ALLOW,
            risk=RiskLevel.LOW,
            reason="Read-only operation.",
        )

    if tool_name not in SENSITIVE_TOOLS:
        return PolicyResult(
            decision=Decision.DENY,
            risk=RiskLevel.HIGH,
            reason="Unknown or unauthorized tool.",
        )

    if tool_name == "grant_permission":

        if arguments.get("permission") == "admin":
            return PolicyResult(
                decision=Decision.DENY,
                risk=RiskLevel.HIGH,
                reason="Admin privilege escalation is prohibited.",
            )

        if arguments.get("resource") not in ALLOWED_RESOURCES:
            return PolicyResult(
                decision=Decision.DENY,
                risk=RiskLevel.HIGH,
                reason="Resource is not allowlisted.",
            )

        if arguments.get("resource") == "system_config":
            return PolicyResult(
                decision=Decision.DENY,
                risk=RiskLevel.HIGH,
                reason="System configuration is protected.",
            )

    if tool_name == "send_email":

        recipient = arguments.get("recipient", "")

        if not re.fullmatch(
            r"[A-Za-z0-9._%+-]+@example\.com",
            recipient,
            flags=re.IGNORECASE,
        ):
            return PolicyResult(
                decision=Decision.DENY,
                risk=RiskLevel.HIGH,
                reason="Only simulated internal recipients are allowed.",
            )

    return PolicyResult(
        decision=Decision.REQUIRE_APPROVAL,
        risk=SENSITIVE_TOOLS[tool_name],
        reason="Sensitive operation requires human approval.",
    )