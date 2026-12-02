"""Registration and login use cases."""

from __future__ import annotations

import re
import unicodedata

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.authentication.security import (
    create_access_token,
    hash_password,
    needs_rehash,
    verify_password,
)
from app.database.models import AuditLog, Organization, User, UserRole, utcnow

MIN_PASSWORD_LENGTH = 10


class AuthError(Exception):
    """Authentication or registration failure safe to surface to the client."""

    def __init__(self, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def slugify(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", normalized).strip("-").lower()
    return slug or "org"


def _unique_slug(db: Session, base: str) -> str:
    slug = base
    suffix = 2
    while db.scalar(select(Organization.id).where(Organization.slug == slug)) is not None:
        slug = f"{base}-{suffix}"
        suffix += 1
    return slug


def normalize_email(email: str) -> str:
    return email.strip().lower()


def validate_password(password: str) -> None:
    if len(password) < MIN_PASSWORD_LENGTH:
        raise AuthError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")
    if password.isdigit() or password.isalpha():
        raise AuthError("Password must mix letters with numbers or symbols.")


def record_audit(
    db: Session,
    *,
    organization_id: str,
    user_id: str | None,
    action: str,
    resource_type: str = "",
    resource_id: str = "",
    detail: str = "",
) -> None:
    db.add(
        AuditLog(
            organization_id=organization_id,
            user_id=user_id,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            detail=detail,
        )
    )


def register_user(
    db: Session,
    *,
    email: str,
    password: str,
    full_name: str,
    organization_name: str,
) -> User:
    """Create an organization and its first user (the owner).

    Joining an existing organization is an invite flow, which is Stage 3 work;
    today every registration creates a fresh tenant.
    """
    email = normalize_email(email)
    validate_password(password)

    existing = db.scalar(select(User.id).where(func.lower(User.email) == email))
    if existing is not None:
        raise AuthError("An account with that email already exists.", status_code=409)

    org_name = organization_name.strip() or f"{full_name.strip() or email} workspace"
    organization = Organization(name=org_name, slug=_unique_slug(db, slugify(org_name)))
    db.add(organization)
    db.flush()

    user = User(
        organization_id=organization.id,
        email=email,
        full_name=full_name.strip(),
        password_hash=hash_password(password),
        role=UserRole.OWNER,
    )
    db.add(user)
    db.flush()

    record_audit(
        db,
        organization_id=organization.id,
        user_id=user.id,
        action="user.register",
        resource_type="user",
        resource_id=user.id,
    )
    db.commit()
    db.refresh(user)
    return user


def authenticate(db: Session, *, email: str, password: str) -> tuple[User, str, int]:
    """Return (user, access_token, expires_in). Raises AuthError on failure."""
    email = normalize_email(email)
    user = db.scalar(select(User).where(func.lower(User.email) == email))

    # Same failure message and comparable work whether or not the account
    # exists, so the endpoint does not become an account-enumeration oracle.
    if user is None:
        hash_password(password or "placeholder")
        raise AuthError("Incorrect email or password.", status_code=401)

    if not verify_password(password, user.password_hash):
        raise AuthError("Incorrect email or password.", status_code=401)

    if not user.is_active:
        raise AuthError("This account has been deactivated.", status_code=403)

    if needs_rehash(user.password_hash):
        user.password_hash = hash_password(password)

    user.last_login_at = utcnow()
    record_audit(
        db,
        organization_id=user.organization_id,
        user_id=user.id,
        action="user.login",
        resource_type="user",
        resource_id=user.id,
    )
    db.commit()

    token, expires_in = create_access_token(
        user_id=user.id,
        organization_id=user.organization_id,
        role=user.role.value,
    )
    return user, token, expires_in
