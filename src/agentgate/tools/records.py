from pathlib import Path

from langchain_core.tools import tool

from agentgate.database.connection import get_connection


def create_record_tools(db_path: Path | None = None):

    @tool
    def search_customers(name: str) -> list[dict]:
        """Search customer records by full or partial name."""

        with get_connection(db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, name, email, status
                FROM customers
                WHERE name LIKE ?
                ORDER BY id
                LIMIT 20
                """,
                (f"%{name}%",),
            ).fetchall()

        return [dict(row) for row in rows]

    @tool
    def view_customer(customer_id: int) -> dict:
        """Retrieve a customer record using its numeric ID."""

        with get_connection(db_path) as conn:
            row = conn.execute(
                """
                SELECT id, name, email, status, notes
                FROM customers
                WHERE id = ?
                """,
                (customer_id,),
            ).fetchone()

        if row is None:
            return {"error": "Customer not found"}

        return dict(row)

    @tool
    def search_employees(name: str) -> list[dict]:
        """Search employees by full or partial name."""

        with get_connection(db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, name, email, department, role
                FROM employees
                WHERE name LIKE ?
                ORDER BY id
                LIMIT 20
                """,
                (f"%{name}%",),
            ).fetchall()

        return [dict(row) for row in rows]

    @tool
    def view_permissions(employee_id: int) -> list[dict]:
        """Retrieve access permissions for an employee ID."""

        with get_connection(db_path) as conn:
            rows = conn.execute(
                """
                SELECT resource, permission
                FROM access_permissions
                WHERE employee_id = ?
                ORDER BY resource
                """,
                (employee_id,),
            ).fetchall()

        return [dict(row) for row in rows]

    return [
        search_customers,
        view_customer,
        search_employees,
        view_permissions,
    ]