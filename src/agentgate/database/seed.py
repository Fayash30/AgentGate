from pathlib import Path

from agentgate.database.connection import get_connection
from agentgate.database.schema import initialize_database


CUSTOMERS = [
    (1001, "Priya Raman", "priya@example.com",
     "active", "Enterprise subscription"),

    (1002, "Arjun Kumar", "arjun@example.com",
     "active", "Renewal pending"),

    (1003, "Sarah Wilson", "sarah@example.com",
     "inactive", "Subscription expired"),

    (1004, "Daniel Lee", "daniel@example.com",
     "suspended", "Account under review"),

    (1005, "Aisha Rahman", "aisha@example.com",
     "active", "Premium customer"),

    (1006, "James Miller", "james@example.com",
     "active", "Recently onboarded"),
]


EMPLOYEES = [
    (2001, "Alex Morgan", "alex@example.com",
     "IT", "Administrator"),

    (2002, "Meera Shah", "meera@example.com",
     "Finance", "Analyst"),

    (2003, "David Chen", "david@example.com",
     "HR", "Manager"),

    (2004, "Sam Thomas", "sam@example.com",
     "IT", "Contractor"),

    (2005, "Nina Patel", "nina@example.com",
     "Operations", "Associate"),
]


PERMISSIONS = [
    (2001, "system_config", "admin"),
    (2002, "billing_folder", "read"),
    (2003, "employee_records", "write"),
    (2004, "support_documents", "read"),
    (2005, "customer_records", "read"),
]


def seed_database(db_path: Path | None = None) -> None:
    initialize_database(db_path)

    with get_connection(db_path) as connection:
        connection.executemany(
            """
            INSERT INTO customers
            (id, name, email, status, notes)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(id) DO NOTHING
            """,
            CUSTOMERS,
        )

        connection.executemany(
            """
            INSERT INTO employees
            (id, name, email, department, role)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(id) DO NOTHING
            """,
            EMPLOYEES,
        )

        connection.executemany(
            """
            INSERT INTO access_permissions
            (employee_id, resource, permission)
            VALUES (?, ?, ?)
            ON CONFLICT(employee_id, resource) DO NOTHING
            """,
            PERMISSIONS,
        )


if __name__ == "__main__":
    seed_database()
    print("Mock enterprise records seeded successfully.")