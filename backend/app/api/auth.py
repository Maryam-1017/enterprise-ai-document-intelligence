"""Authentication endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.api.deps import CurrentUser, DbSession
from app.api.schemas import (
    LoginRequest,
    OrganizationOut,
    RegisterRequest,
    TokenResponse,
    UserOut,
)
from app.authentication.security import create_access_token
from app.authentication.service import AuthError, authenticate, register_user
from app.database.models import Organization

router = APIRouter(prefix="/auth", tags=["authentication"])


def _user_out(user) -> UserOut:
    return UserOut(
        id=user.id,
        email=user.email,
        full_name=user.full_name,
        role=user.role.value,
        organization_id=user.organization_id,
        created_at=user.created_at,
    )


@router.post("/register", response_model=TokenResponse, status_code=201)
def register(payload: RegisterRequest, db: DbSession) -> TokenResponse:
    """Create a workspace and its owner, then sign them straight in."""
    try:
        user = register_user(
            db,
            email=payload.email,
            password=payload.password,
            full_name=payload.full_name,
            organization_name=payload.organization_name,
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    token, expires_in = create_access_token(
        user_id=user.id, organization_id=user.organization_id, role=user.role.value
    )
    return TokenResponse(access_token=token, expires_in=expires_in, user=_user_out(user))


@router.post("/login", response_model=TokenResponse)
def login(payload: LoginRequest, db: DbSession) -> TokenResponse:
    try:
        user, token, expires_in = authenticate(db, email=payload.email, password=payload.password)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    return TokenResponse(access_token=token, expires_in=expires_in, user=_user_out(user))


@router.get("/me", response_model=UserOut)
def me(user: CurrentUser) -> UserOut:
    return _user_out(user)


@router.get("/organization", response_model=OrganizationOut)
def organization(user: CurrentUser, db: DbSession) -> OrganizationOut:
    org = db.get(Organization, user.organization_id)
    if org is None:  # pragma: no cover - FK guarantees it exists
        raise HTTPException(status_code=404, detail="Organization not found.")
    return OrganizationOut.model_validate(org)
