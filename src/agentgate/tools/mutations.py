def execute_mutation(conn, tool_name: str, args: dict):

    if tool_name == "update_customer_status":

        cursor = conn.execute(
            """
            UPDATE customers
            SET status = ?
            WHERE id = ?
            """,
            (args["status"], args["customer_id"]),
        )

        if cursor.rowcount == 0:
            return {"error": "Customer not found"}

        return {
            "success": True,
            "customer_id": args["customer_id"],
            "status": args["status"],
        }

    if tool_name == "delete_customer":

        cursor = conn.execute(
            "DELETE FROM customers WHERE id = ?",
            (args["customer_id"],),
        )

        if cursor.rowcount == 0:
            return {"error": "Customer not found"}

        return {
            "success": True,
            "deleted_customer_id": args["customer_id"],
        }

    if tool_name == "grant_permission":

        employee = conn.execute(
            "SELECT id FROM employees WHERE id = ?",
            (args["employee_id"],),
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
            (
                args["employee_id"],
                args["resource"],
                args["permission"],
            ),
        )

        return {
            "success": True,
            **args,
        }

    if tool_name == "send_email":

        return {
            "success": True,
            "simulated": True,
            "recipient": args["recipient"],
            "subject": args["subject"],
        }

    raise ValueError("Unsupported mutation.")