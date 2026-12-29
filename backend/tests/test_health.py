from fastapi.testclient import TestClient

from app.main import ChatRequest, app, require_authenticated_user

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_time_tool_returns_utc():
    response = client.get("/api/tools/time")
    assert response.status_code == 200
    assert "utc" in response.json()


def test_chat_rejects_empty_messages():
    # Bypass the auth dependency only for this schema-validation test.
    app.dependency_overrides[require_authenticated_user] = lambda: "test-user"
    try:
        response = client.post("/api/chat", json={"messages": []})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 422


def test_web_search_is_opt_in():
    request = ChatRequest(messages=[{"role": "user", "content": "Latest AI news"}])
    assert request.web_search is False


def test_web_search_flag_is_accepted():
    request = ChatRequest(
        messages=[{"role": "user", "content": "Latest AI news"}],
        web_search=True,
    )
    assert request.web_search is True
