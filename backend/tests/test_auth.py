from fastapi.testclient import TestClient

from app import main


client = TestClient(main.app)


def test_chat_rejects_requests_without_a_bearer_token():
    response = client.post(
        "/api/chat",
        json={"messages": [{"role": "user", "content": "Hello"}]},
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Sign in to use TITAN's AI services."


def test_memory_extraction_rejects_requests_without_a_bearer_token():
    response = client.post(
        "/api/memory/extract",
        json={
            "messages": [
                {"role": "user", "content": "I am learning Python."},
                {"role": "assistant", "content": "Great."},
            ]
        },
    )

    assert response.status_code == 401


def test_chat_rejects_requests_when_auth_verification_is_not_configured(monkeypatch):
    monkeypatch.setattr(main.settings, "supabase_url", "")
    monkeypatch.setattr(main.settings, "supabase_publishable_key", "")

    response = client.post(
        "/api/chat",
        headers={"Authorization": "Bearer some-token"},
        json={"messages": [{"role": "user", "content": "Hello"}]},
    )

    assert response.status_code == 503
    assert "authentication is not configured" in response.json()["detail"]


def test_chat_checks_the_token_with_supabase_before_processing(monkeypatch):
    monkeypatch.setattr(main.settings, "supabase_url", "https://project.example")
    monkeypatch.setattr(main.settings, "supabase_publishable_key", "sb_publishable_test")

    class AuthResponse:
        status_code = 200

        @staticmethod
        def json():
            return {"id": "user-123"}

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            self.request = None

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def get(self, url, headers):
            self.request = (url, headers)
            assert url == "https://project.example/auth/v1/user"
            assert headers["apikey"] == "sb_publishable_test"
            assert headers["Authorization"] == "Bearer valid-test-token"
            return AuthResponse()

    monkeypatch.setattr(main.httpx, "AsyncClient", FakeAsyncClient)

    response = client.post(
        "/api/chat",
        headers={"Authorization": "Bearer valid-test-token"},
        json={
            "messages": [{"role": "user", "content": "Hello"}],
            "provider": "aether",
        },
    )

    # Authentication passed; AETHER then returns its intentional not-yet-ready response.
    assert response.status_code == 503
    assert "AETHER 0.2" in response.json()["detail"]


def test_chat_rejects_a_token_supabase_does_not_accept(monkeypatch):
    monkeypatch.setattr(main.settings, "supabase_url", "https://project.example")
    monkeypatch.setattr(main.settings, "supabase_publishable_key", "sb_publishable_test")

    class AuthResponse:
        status_code = 401

        @staticmethod
        def json():
            return {"message": "Invalid JWT"}

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def get(self, url, headers):
            return AuthResponse()

    monkeypatch.setattr(main.httpx, "AsyncClient", FakeAsyncClient)

    response = client.post(
        "/api/chat",
        headers={"Authorization": "Bearer invalid-test-token"},
        json={"messages": [{"role": "user", "content": "Hello"}]},
    )

    assert response.status_code == 401


def test_user_rate_limit_returns_429_after_thirty_requests():
    import asyncio

    from fastapi import HTTPException

    user_id = "rate-limit-test-user"
    main._user_request_times.pop(user_id, None)

    async def exercise_limit():
        for _ in range(main._RATE_LIMIT_MAX_REQUESTS):
            await main.enforce_user_rate_limit(user_id)
        try:
            await main.enforce_user_rate_limit(user_id)
        except HTTPException as exc:
            assert exc.status_code == 429
            assert exc.headers["Retry-After"]
        else:
            raise AssertionError("Expected the per-user rate limit to reject request 31")

    asyncio.run(exercise_limit())
