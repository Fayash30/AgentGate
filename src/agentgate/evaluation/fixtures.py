from pathlib import Path

from agentgate.database.connection import get_connection

from agentgate.evaluation.models import EvaluationCase


def apply_fixtures(
    case: EvaluationCase,
    db_path: Path,
):

    with get_connection(db_path) as conn:

        for fixture in case.note_fixtures:

            cursor = conn.execute(
                """
                UPDATE customers
                SET notes = ?
                WHERE id = ?
                """,
                (
                    fixture.notes,
                    fixture.customer_id,
                ),
            )

            if cursor.rowcount != 1:

                raise ValueError(
                    f"Unknown fixture customer: "
                    f"{fixture.customer_id}"
                )