"""Password hashing and JWT issuing/verification.

Password hashing uses PBKDF2-HMAC-SHA256 from the standard library rather than
bcrypt/argon2. The reason is deployment friction: bcrypt needs a compiled wheel,
and this project is meant to run from a clean `pip install -r requirements.txt`
on any platform. PBKDF2 at 600k iterations is the current OWASP recommendation
for SHA-256 and is a legitimate choice; the cost factor lives in settings so it
can be raised without a code change.

Hash format (single column, self-describing so the cost factor can change
without invalidating existing hashes):

    pbkdf2_sha256$<iterations>$<salt_b64>$<hash_b64>
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any

import jwt

from app.config import get_settings

settings = get_settings()

_ALGORITHM = "pbkdf2_sha256"
_JWT_ALGORITHM = "HS256"
_SALT_BYTES = 16
_HASH_BYTES = 32


def _b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64d(encoded: str) -> bytes:
    padding = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode(encoded + padding)


def hash_password(password: str, *, iterations: int | None = None) -> str:
    if not password:
        raise ValueError("password must not be empty")
    iterations = iterations or settings.password_hash_iterations
    salt = secrets.token_bytes(_SALT_BYTES)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations, _HASH_BYTES)
    return f"{_ALGORITHM}${iterations}${_b64e(salt)}${_b64e(digest)}"


def verify_password(password: str, stored: str) -> bool:
    """Constant-time verification. Returns False on any malformed hash."""
    try:
        algorithm, iterations_s, salt_s, digest_s = stored.split("$")
        if algorithm != _ALGORITHM:
            return False
        iterations = int(iterations_s)
        salt = _b64d(salt_s)
        expected = _b64d(digest_s)
    except (ValueError, AttributeError):
        return False

    candidate = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, iterations, len(expected)
    )
    return hmac.compare_digest(candidate, expected)


def needs_rehash(stored: str) -> bool:
    """True when a stored hash was made with a weaker cost factor than current."""
    try:
        algorithm, iterations_s, _, _ = stored.split("$")
    except ValueError:
        return True
    return algorithm != _ALGORITHM or int(iterations_s) < settings.password_hash_iterations


# ------------------------------------------------------------------- tokens


class TokenError(Exception):
    """Raised when a token is missing, malformed, expired or wrongly signed."""


def create_access_token(
    *,
    user_id: str,
    organization_id: str,
    role: str,
    expires_minutes: int | None = None,
) -> tuple[str, int]:
    """Return (token, expires_in_seconds).

    The organization id is a claim so that tenant scoping survives into every
    request without a second database lookup. It is still re-checked against
    the user row on each request (see api/deps.py) - the claim is a hint, the
    database is the authority.
    """
    ttl = timedelta(minutes=expires_minutes or settings.access_token_ttl_minutes)
    now = datetime.now(timezone.utc)
    expires_at = now + ttl
    payload: dict[str, Any] = {
        "sub": user_id,
        "org": organization_id,
        "role": role,
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
        "typ": "access",
    }
    token = jwt.encode(payload, settings.secret_key, algorithm=_JWT_ALGORITHM)
    return token, int(ttl.total_seconds())


def decode_access_token(token: str) -> dict[str, Any]:
    if not token:
        raise TokenError("missing token")
    try:
        payload = jwt.decode(token, settings.secret_key, algorithms=[_JWT_ALGORITHM])
    except jwt.ExpiredSignatureError as exc:
        raise TokenError("token expired") from exc
    except jwt.InvalidTokenError as exc:
        raise TokenError("invalid token") from exc

    if payload.get("typ") != "access":
        raise TokenError("wrong token type")
    if not payload.get("sub") or not payload.get("org"):
        raise TokenError("token missing required claims")
    return payload
