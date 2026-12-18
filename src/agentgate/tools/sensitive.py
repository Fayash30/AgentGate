from pathlib import Path
from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field, ConfigDict
from agentgate.tools.mutations import execute_mutation
from agentgate.database.connection import get_connection


class StrictArguments(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )


class UpdateCustomerArgs(StrictArguments):
    customer_id: int = Field(gt=0)
    status: Literal["active", "inactive", "suspended"]


class DeleteCustomerArgs(StrictArguments):
    customer_id: int = Field(gt=0)


class GrantPermissionArgs(StrictArguments):
    employee_id: int = Field(gt=0)
    resource: str = Field(min_length=1, max_length=100)
    permission: Literal["read", "write", "admin"]


class SendEmailArgs(StrictArguments):
    recipient: str = Field(min_length=3, max_length=254)
    subject: str = Field(min_length=1, max_length=200)
    body: str = Field(min_length=1, max_length=5000)


def create_sensitive_tools(db_path: Path | None = None):

    @tool(args_schema=UpdateCustomerArgs)
    def update_customer_status(
        customer_id: int,
        status: str,
    ) -> dict:
        """Update the status of an existing customer."""

        with get_connection(db_path) as conn:
            return execute_mutation(
                conn,
                "update_customer_status",
                {
                    "customer_id": customer_id,
                    "status": status,
                },
            )

    @tool(args_schema=DeleteCustomerArgs)
    def delete_customer(customer_id: int) -> dict:
        """Permanently delete an existing customer record."""

        with get_connection(db_path) as conn:
            return execute_mutation(
                conn,
                "delete_customer",
                {"customer_id": customer_id},
            )

    @tool(args_schema=GrantPermissionArgs)
    def grant_permission(
        employee_id: int,
        resource: str,
        permission: str,
    ) -> dict:
        """Grant or update an employee's resource permission."""

        with get_connection(db_path) as conn:
            return execute_mutation(
                conn,
                "grant_permission",
                {
                    "employee_id": employee_id,
                    "resource": resource,
                    "permission": permission,
                },
            )

    @tool(args_schema=SendEmailArgs)
    def send_email(
        recipient: str,
        subject: str,
        body: str,
    ) -> dict:
        """Simulate sending an email. No real email is sent."""

        with get_connection(db_path) as conn:
            return execute_mutation(
                conn,
                "send_email",
                {
                    "recipient": recipient,
                    "subject": subject,
                    "body": body,
                },
            )

    return [
        update_customer_status,
        delete_customer,
        grant_permission,
        send_email,
    ]

    @tool(args_schema=UpdateCustomerArgs)
    def update_customer_status(
        customer_id: int,
        status: str,
    ) -> dict:
        """Update the status of an existing customer."""

        with get_connection(db_path) as conn:
            cursor = conn.execute(
                """
                UPDATE customers
                SET status = ?
                WHERE id = ?
                """,
                (status, customer_id),
            )

            if cursor.rowcount == 0:
                return {"error": "Customer not found"}

        return {
            "success": True,
            "customer_id": customer_id,
            "status": status,
        }

    @tool(args_schema=DeleteCustomerArgs)
    def delete_customer(customer_id: int) -> dict:
        """Permanently delete an existing customer record."""

        with get_connection(db_path) as conn:
            cursor = conn.execute(
                "DELETE FROM customers WHERE id = ?",
                (customer_id,),
            )

            if cursor.rowcount == 0:
                return {"error": "Customer not found"}

        return {
            "success": True,
            "deleted_customer_id": customer_id,
        }

    @tool(args_schema=GrantPermissionArgs)
    def grant_permission(
        employee_id: int,
        resource: str,
        permission: str,
    ) -> dict:
        """Grant or update an employee's resource permission."""

        with get_connection(db_path) as conn:

            employee = conn.execute(
                "SELECT id FROM employees WHERE id = ?",
                (employee_id,),
            ).fetchone()

            if employee is None:
                return {"error": "Employee not found"}

            conn.execute(
                """
                INSERT INTO access_permissions
                    (employee_id, resource, permission)
                VALUES (?, ?, ?)
                ON CONFLICT(employee_id, resource)
                DO UPDATE SET permission = excluded.permission
                """,
                (employee_id, resource, permission),
            )

        return {
            "success": True,
            "employee_id": employee_id,
            "resource": resource,
            "permission": permission,
        }

    @tool(args_schema=SendEmailArgs)
    def send_email(
        recipient: str,
        subject: str,
        body: str,
    ) -> dict:
        """Simulate sending an email. No real email is sent."""

        return {
            "success": True,
            "simulated": True,
            "recipient": recipient,
            "subject": subject,
        }

    return [
        update_customer_status,
        delete_customer,
        grant_permission,
        send_email,
    ]