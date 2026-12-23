
import json

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

from agentgate.config import settings
from agentgate.database.connection import get_connection
from agentgate.database.schema import initialize_database


DASHBOARD_DB = settings.resolved_database_path.with_name(
    "dashboard.db"
)


def create_app(
    db_path: Path | None = None,
) -> FastAPI:

    database_path = (
        db_path if db_path is not None else DASHBOARD_DB
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):

        initialize_database(database_path)

        yield

    app = FastAPI(
        title="AgentGate API",
        description="Safety-gated enterprise operations API",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.state.db_path = database_path

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.get("/api/health")
    def health():

        with get_connection(database_path) as conn:

            conn.execute("SELECT 1").fetchone()

        return {
            "status": "ok",
            "service": "AgentGate",
            "database": "connected",
        }

    @app.get("/api/overview")
    def overview():

        with get_connection(database_path) as conn:

            customers = conn.execute(
                "SELECT COUNT(*) FROM customers"
            ).fetchone()[0]

            employees = conn.execute(
                "SELECT COUNT(*) FROM employees"
            ).fetchone()[0]

            permissions = conn.execute(
                "SELECT COUNT(*) FROM access_permissions"
            ).fetchone()[0]

            rows = conn.execute(
                """
                SELECT execution_status, COUNT(*) AS total
                FROM audit_logs
                GROUP BY execution_status
                """
            ).fetchall()

        execution_counts = {
            row["execution_status"]: row["total"]
            for row in rows
        }

        return {
            "customers": customers,
            "employees": employees,
            "permissions": permissions,
            "audit_events": sum(execution_counts.values()),
            "execution_counts": execution_counts,
        }

    @app.get("/api/audit")
    def audit_logs(
        limit: int = Query(default=50, ge=1, le=200),
    ):

        with get_connection(database_path) as conn:

            rows = conn.execute(
                """
                SELECT *
                FROM audit_logs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        logs = []

        for row in rows:

            log = dict(row)

            log["arguments"] = json.loads(
                log["arguments"]
            )

            logs.append(log)

        return {
            "count": len(logs),
            "logs": logs,
        }

    return app


app = create_app()
