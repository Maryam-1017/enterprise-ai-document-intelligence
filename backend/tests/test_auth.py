"""Authentication, password hashing and token handling."""

from __future__ import annotations

import pytest

from app.authentication.security import (
    TokenError,
    create_access_token,
    decode_access_token,
    hash_password,
    needs_rehash,
    verify_password,
)


class TestPasswordHashing:
    def test_roundtrip(self):
        stored = hash_password("correct-horse-battery-7", iterations=1000)
        assert verify_password("correct-horse-battery-7", stored)
        assert not verify_password("wrong-password", stored)

    def test_salted_per_call(self):
        a = hash_password("same-password-123", iterations=1000)
        b = hash_password("same-password-123", iterations=1000)
        assert a != b, "identical passwords must not produce identical hashes"
        assert verify_password("same-password-123", a)
        assert verify_password("same-password-123", b)

    def test_plaintext_never_stored(self):
        stored = hash_password("supersecret-value-9", iterations=1000)
        assert "supersecret-value-9" not in stored

    @pytest.mark.parametrize(
        "malformed", ["", "garbage", "pbkdf2_sha256$notanumber$a$b", "md5$1$a$b", "a$b$c"]
    )
    def test_malformed_hash_rejected(self, malformed):
        assert verify_password("anything", malformed) is False

    def test_needs_rehash_on_weaker_cost(self):
        from app.config import get_settings

        current = get_settings().password_hash_iterations
        assert needs_rehash(hash_password("x" * 12, iterations=current - 1)) is True
        assert needs_rehash(hash_password("x" * 12, iterations=current)) is False
        assert needs_rehash("not-a-hash") is True


class TestTokens:
    def test_roundtrip_carries_claims(self):
        token, expires_in = create_access_token(user_id="u1", organization_id="o1", role="owner")
        payload = decode_access_token(token)
        assert payload["sub"] == "u1"
        assert payload["org"] == "o1"
        assert payload["role"] == "owner"
        assert expires_in > 0

    def test_expired_token_rejected(self):
        token, _ = create_access_token(
            user_id="u1", organization_id="o1", role="owner", expires_minutes=-1
        )
        with pytest.raises(TokenError, match="expired"):
            decode_access_token(token)

    def test_tampered_token_rejected(self):
        token, _ = create_access_token(user_id="u1", organization_id="o1", role="owner")
        head, payload, signature = token.split(".")
        tampered = f"{head}.{payload}.{signature[:-4]}AAAA"
        with pytest.raises(TokenError):
            decode_access_token(tampered)

    def test_unsigned_token_rejected(self):
        """The alg=none attack must not produce a usable token."""
        import jwt

        forged = jwt.encode({"sub": "u1", "org": "o1", "typ": "access"}, "", algorithm="none")
        with pytest.raises(TokenError):
            decode_access_token(forged)


class TestRegistrationAPI:
    def test_register_creates_workspace_and_signs_in(self, client):
        response = client.post(
            "/api/v1/auth/register",
            json={
                "email": "Owner@Example.com",
                "password": "correct-horse-battery-7",
                "full_name": "Owner",
                "organization_name": "Acme Legal",
            },
        )
        assert response.status_code == 201, response.text
        body = response.json()
        assert body["token_type"] == "bearer"
        assert body["user"]["role"] == "owner"
        # Email is normalised so Owner@ and owner@ are the same account.
        assert body["user"]["email"] == "owner@example.com"

    def test_duplicate_email_rejected(self, client, register):
        auth = register("dupe@example.com")
        response = client.post(
            "/api/v1/auth/register",
            json={
                "email": "DUPE@example.com",
                "password": auth["password"],
                "full_name": "Other",
                "organization_name": "Other Org",
            },
        )
        assert response.status_code == 409

    @pytest.mark.parametrize("weak", ["short", "1234567890", "abcdefghijk"])
    def test_weak_passwords_rejected(self, client, weak):
        response = client.post(
            "/api/v1/auth/register",
            json={
                "email": "weak@example.com",
                "password": weak,
                "full_name": "W",
                "organization_name": "W",
            },
        )
        assert response.status_code in (400, 422)

    def test_login_and_me(self, client, register):
        auth = register("login@example.com")
        response = client.post(
            "/api/v1/auth/login",
            json={"email": "login@example.com", "password": auth["password"]},
        )
        assert response.status_code == 200
        token = response.json()["access_token"]

        me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert me.status_code == 200
        assert me.json()["email"] == "login@example.com"

    def test_wrong_password_rejected(self, client, register):
        register("real@example.com")
        response = client.post(
            "/api/v1/auth/login", json={"email": "real@example.com", "password": "wrong-password-1"}
        )
        assert response.status_code == 401

    def test_unknown_email_gives_same_error(self, client, register):
        register("known@example.com")
        unknown = client.post(
            "/api/v1/auth/login",
            json={"email": "nobody@example.com", "password": "whatever-123"},
        )
        wrong = client.post(
            "/api/v1/auth/login",
            json={"email": "known@example.com", "password": "whatever-123"},
        )
        # Identical response: the endpoint must not reveal which emails exist.
        assert unknown.status_code == wrong.status_code == 401
        assert unknown.json()["detail"] == wrong.json()["detail"]

    @pytest.mark.parametrize(
        "headers",
        [{}, {"Authorization": "Bearer nonsense"}, {"Authorization": "Basic abc"}],
    )
    def test_protected_routes_require_a_valid_token(self, client, headers):
        assert client.get("/api/v1/auth/me", headers=headers).status_code == 401
        assert client.get("/api/v1/documents", headers=headers).status_code == 401
