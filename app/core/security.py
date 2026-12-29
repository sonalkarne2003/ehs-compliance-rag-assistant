from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import settings
from app.db.models import ClassificationEnum, RoleEnum

ROLE_PERMISSIONS: dict[RoleEnum, list[ClassificationEnum]] = {
    RoleEnum.EMPLOYEE: [
        ClassificationEnum.PUBLIC,
    ],
    RoleEnum.EHS_STAFF: [
        ClassificationEnum.PUBLIC,
        ClassificationEnum.INTERNAL,
    ],
    RoleEnum.EHS_MANAGER: [
        ClassificationEnum.PUBLIC,
        ClassificationEnum.INTERNAL,
        ClassificationEnum.RESTRICTED,
    ],
}

bearer_scheme = HTTPBearer(auto_error=True)


def get_permitted_classifications(role: RoleEnum) -> list[ClassificationEnum]:
    # Fails closed: unknown role returns empty list (zero results)
    return ROLE_PERMISSIONS.get(role, [])


def create_access_token(user_id: int, role: RoleEnum) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(user_id),
        "role": role.value,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=settings.jwt_expire_minutes)).timestamp()),
    }
    return jwt.encode(payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
) -> tuple[int, RoleEnum]:
    token = credentials.credentials
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret_key,
            algorithms=[settings.jwt_algorithm],
        )
        user_id = int(payload["sub"])
        role = RoleEnum(payload["role"])
        return user_id, role
    except (jwt.PyJWTError, KeyError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token",
        ) from exc