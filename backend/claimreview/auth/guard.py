"""Who is calling, and may they? Session cookie for the browser, Bearer JWT for API clients."""

from __future__ import annotations

import secrets
import time
from collections.abc import Callable
from functools import wraps
from typing import Any

from flask import current_app, g, request, session

from ..errors import ApiError
from .oidc import AuthError, User

UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}


def _oidc():
    return current_app.extensions["claimreview"].oidc


def start_session(user: User, expires_at: int) -> None:
    session.clear()
    session["user"] = user.to_dict()
    session["exp"] = int(expires_at)
    session["csrf"] = secrets.token_urlsafe(24)
    session.permanent = True


def current_user() -> User | None:
    if "user" in g:
        return g.user
    user = None
    auth = request.headers.get("Authorization", "")
    if auth.startswith("Bearer "):
        oidc = _oidc()
        if oidc is None:
            raise ApiError(401, "unauthorized", "Bearer tokens are not accepted: OIDC is not configured.")
        try:
            claims = oidc.verify(auth[7:].strip(), audience=oidc.settings.audience)
        except AuthError as exc:
            raise ApiError(401, "invalid_token", str(exc)) from exc
        user = oidc.user_from_claims(claims)
        g.auth_method = "bearer"
    elif "user" in session:
        if session.get("exp", 0) < time.time():
            session.clear()
        else:
            user = User.from_dict(session["user"])
            g.auth_method = "session"
    g.user = user
    return user


def require(role: str | None = None) -> Callable:
    def decorator(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any):
            user = current_user()
            if user is None:
                raise ApiError(401, "unauthorized", "Sign in first.")
            if request.method in UNSAFE_METHODS and g.get("auth_method") == "session":
                # Cookie auth: require the CSRF token from /auth/me in a header.
                sent = request.headers.get("X-CSRF-Token", "")
                if not secrets.compare_digest(sent, session.get("csrf", "")):
                    raise ApiError(403, "csrf_failed", "Missing or wrong X-CSRF-Token header.")
            if role and not user.has(role):
                raise ApiError(403, "forbidden", f"This needs the {role} role.")
            return fn(*args, **kwargs)

        return wrapper

    return decorator
