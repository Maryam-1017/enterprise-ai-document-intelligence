"""Shared request dependencies: the current user, and role gates."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Header, HTTPException, status
from sqlalchemy.orm import Session

from app.authentication.security import TokenError, decode_access_token
from app.database.models import User, UserRole
from app.database.session import get_db

_UNAUTHORIZED = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Not authenticated.",
    headers={"WWW-Authenticate": "Bearer"},
)


def get_current_user(
    db: Annotated[Session, Depends(get_db)],
    authorization: Annotated[str | None, Header()] = None,
) -> User:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise _UNAUTHORIZED

    try:
        payload = decode_access_token(authorization.split(" ", 1)[1].strip())
    except TokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    user = db.get(User, payload["sub"])
    if user is None or not user.is_active:
        raise _UNAUTHORIZED

    # The token carries the organization, but the database is the authority.
    # A token issued before a user moved organizations must not grant access
    # to the old tenant's documents.
    if user.organization_id != payload.get("org"):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token no longer valid for this account. Sign in again.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]
DbSession = Annotated[Session, Depends(get_db)]

_RANK = {UserRole.VIEWER: 0, UserRole.MEMBER: 1, UserRole.ADMIN: 2, UserRole.OWNER: 3}


def require_role(minimum: UserRole):
    """Dependency factory gating an endpoint on a minimum role."""

    def dependency(user: CurrentUser) -> User:
        if _RANK.get(user.role, 0) < _RANK[minimum]:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"This action requires the {minimum.value} role or higher.",
            )
        return user

    return dependency


RequireMember = Annotated[User, Depends(require_role(UserRole.MEMBER))]
RequireAdmin = Annotated[User, Depends(require_role(UserRole.ADMIN))]
