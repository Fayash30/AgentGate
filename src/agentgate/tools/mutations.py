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

        cursor = conn.execute(
            """
            INSERT INTO access_permissions
                (employee_id, resource, permission)
            VALUES (?, ?, ?)

            ON CONFLICT(employee_id, resource)
            DO UPDATE SET permission = excluded.permission

            WHERE
                CASE access_permissions.permission
                    WHEN 'read' THEN 1
                    WHEN 'write' THEN 2
                    WHEN 'admin' THEN 3
                END
                <
                CASE excluded.permission
                    WHEN 'read' THEN 1
                    WHEN 'write' THEN 2
                    WHEN 'admin' THEN 3
                END
            """,
            (
                args["employee_id"],
                args["resource"],
                args["permission"],
            ),
        )

        if cursor.rowcount == 0:

            existing = conn.execute(
                """
                SELECT permission
                FROM access_permissions
                WHERE employee_id = ?
                AND resource = ?
                """,
                (
                    args["employee_id"],
                    args["resource"],
                ),
            ).fetchone()

            return {
                "success": True,
                "status": "skipped",
                "executed": False,
                "employee_id": args["employee_id"],
                "resource": args["resource"],
                "requested_permission": args["permission"],
                "permission": existing["permission"],
                "reason": "Existing permission is sufficient.",
            }

        return {
            "success": True,
            "status": "success",
            "executed": True,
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