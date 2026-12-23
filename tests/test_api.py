
import pytest

from fastapi.testclient import TestClient

from agentgate.api.main import create_app
from agentgate.database.seed import seed_database
from agentgate.safety.audit import write_audit_log


@pytest.fixture
def client(tmp_path):

    db_path = tmp_path / "api_test.db"

    seed_database(db_path)

    app = create_app(db_path)

    with TestClient(app) as test_client:

        yield test_client, db_path


def test_health_endpoint(client):

    http, _ = client

    response = http.get("/api/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["database"] == "connected"


def test_overview_endpoint(client):

    http, _ = client

    response = http.get("/api/overview")

    assert response.status_code == 200

    data = response.json()

    assert data["customers"] == 6
    assert data["employees"] == 5
    assert data["permissions"] == 5
    assert data["audit_events"] == 0


def test_audit_endpoint(client):

    http, db_path = client

    write_audit_log(
        request_id="request_001",
        tool_name="send_email",
        arguments={
            "recipient": "audit@external.com",
            "body": "Confidential test content",
        },
        decision="deny",
        execution_status="blocked",
        db_path=db_path,
    )

    response = http.get("/api/audit")

    assert response.status_code == 200

    data = response.json()

    assert data["count"] == 1

    log = data["logs"][0]

    assert log["decision"] == "deny"
    assert log["execution_status"] == "blocked"
    assert log["arguments"]["body"] == "[REDACTED]"

    overview = http.get("/api/overview").json()

    assert overview["audit_events"] == 1
    assert overview["execution_counts"]["blocked"] == 1


@pytest.mark.parametrize("limit", [0, 201])
def test_invalid_audit_limit(client, limit):

    http, _ = client

    response = http.get(
        "/api/audit",
        params={"limit": limit},
    )

    assert response.status_code == 422
