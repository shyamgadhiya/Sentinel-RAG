from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
import threading
import time

from fastapi import HTTPException, Request, status
import jwt

from app.core.config import Settings
from app.core.schemas import Principal


class SlidingWindowRateLimiter:
    """In-memory per-user sliding window rate limiter (swaps to Redis in production)."""

    def __init__(self, max_per_minute: int = 60):
        self.max_per_minute = max_per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        if self.max_per_minute <= 0:
            return
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            dq = self._hits[key]
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= self.max_per_minute:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Rate limit exceeded. Try again shortly.",
                )
            dq.append(now)


class AuthService:
    """OIDC-ready authentication service with HS256 dev tokens and optional dev headers."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._jwk_client = (
            jwt.PyJWKClient(settings.oidc_jwks_url)
            if settings.oidc_jwks_url
            else None
        )

    def mint_dev_token(
        self,
        *,
        user_id: str,
        email: str | None = None,
        roles: list[str] | None = None,
        groups: list[str] | None = None,
        expires_minutes: int = 480,
    ) -> str:
        if not self.settings.auth_dev_mode:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Dev tokens disabled")
        now = datetime.now(timezone.utc)
        payload = {
            "sub": user_id,
            "email": email or f"{user_id}@local.dev",
            "roles": roles or ["employee"],
            "groups": groups or [],
            "iat": now,
            "exp": now + timedelta(minutes=expires_minutes),
        }
        return jwt.encode(payload, self.settings.jwt_secret, algorithm=self.settings.jwt_algorithm)

    def authenticate_request(self, request: Request) -> Principal:
        auth_header = request.headers.get("Authorization", "")
        if auth_header.lower().startswith("bearer "):
            token = auth_header[7:].strip()
            return self._verify_jwt(token)

        if self.settings.auth_dev_mode:
            user_id = request.headers.get("X-Dev-User", "").strip() or "anonymous"
            roles_raw = request.headers.get("X-Dev-Roles", "")
            groups_raw = request.headers.get("X-Dev-Groups", "")
            roles = [r.strip() for r in roles_raw.split(",") if r.strip()]
            groups = [g.strip() for g in groups_raw.split(",") if g.strip()]
            return Principal(user_id=user_id, roles=roles, groups=groups, auth_mode="dev_header")

        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    def _verify_jwt(self, token: str) -> Principal:
        try:
            if self._jwk_client:
                signing_key = self._jwk_client.get_signing_key_from_jwt(token)
                claims = jwt.decode(
                    token,
                    signing_key.key,
                    algorithms=["RS256", "ES256"],
                    issuer=self.settings.oidc_issuer or None,
                    audience=self.settings.oidc_audience or None,
                    options={"verify_aud": bool(self.settings.oidc_audience)},
                )
                auth_mode = "oidc"
            else:
                claims = jwt.decode(
                    token,
                    self.settings.jwt_secret,
                    algorithms=[self.settings.jwt_algorithm],
                )
                auth_mode = "jwt"
        except jwt.PyJWTError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"Invalid authentication token: {exc}",
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc

        user_id = str(claims.get("sub") or claims.get("preferred_username") or "")
        if not user_id:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token missing 'sub' claim")

        roles = claims.get("roles") or claims.get("realm_access", {}).get("roles", []) or []
        groups = claims.get("groups") or []
        return Principal(
            user_id=user_id,
            email=claims.get("email"),
            roles=[str(r) for r in roles],
            groups=[str(g) for g in groups],
            auth_mode=auth_mode,
        )
