"""
Smoke tests for GET /api/v1/health.
These run against the session-scoped TestClient (graph is mocked in conftest).
"""


def test_health_status_ok(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_health_service_name(client):
    assert client.get("/api/v1/health").json()["service"] == "tutor-backend"


def test_health_tools_loaded(client):
    payload = client.get("/api/v1/health").json()
    assert payload["tools_loaded"] == 7, (
        "Expected 7 tools registered in TUTOR_TOOLS; "
        f"got {payload['tools_loaded']}"
    )


def test_health_version_present(client):
    payload = client.get("/api/v1/health").json()
    assert payload.get("version"), "version field must be a non-empty string"


def test_health_model_present(client):
    payload = client.get("/api/v1/health").json()
    assert payload.get("model"), "model field must be non-empty"
    assert "/" in payload["model"], "model should be 'provider/model-name'"
