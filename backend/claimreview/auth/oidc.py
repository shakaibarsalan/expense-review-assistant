"""OpenID Connect relying party: Authorization Code with PKCE, and JWT checks.

Works with Okta (a custom authorization server such as /oauth2/default, so
access tokens are JWTs) and with any provider that publishes discovery and
JWKS. Token checks: signature against the provider's JWKS (by `kid`, with one
refetch for key rotation), algorithm allowlist, `iss`, `aud`, `exp`, `iat`,
and `nonce` for ID tokens.
"""

from __future__ import annotations

import base64
import hashlib
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib.parse import urlencode

import httpx
import jwt

from ..config import OIDCSettings

ALLOWED_ALGS = ("RS256", "ES256")


class AuthError(Exception):
    pass


class HttpTransport(Protocol):
    def get_json(self, url: str) -> dict[str, Any]: ...

    def post_form(self, url: str, data: dict[str, str], auth: tuple[str, str] | None = None) -> dict[str, Any]: ...


class HttpxTransport:
    def __init__(self, timeout: float = 10.0):
        self.client = httpx.Client(timeout=timeout)

    def get_json(self, url: str) -> dict[str, Any]:
        resp = self.client.get(url)
        resp.raise_for_status()
        return resp.json()

    def post_form(self, url: str, data: dict[str, str], auth: tuple[str, str] | None = None) -> dict[str, Any]:
        resp = self.client.post(url, data=data, auth=auth)
        if resp.status_code >= 400:
            raise AuthError(f"token endpoint returned {resp.status_code}: {resp.text[:200]}")
        return resp.json()


def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def pkce_pair() -> tuple[str, str]:
    verifier = b64url(secrets.token_bytes(48))
    challenge = b64url(hashlib.sha256(verifier.encode()).digest())
    return verifier, challenge


@dataclass
class AuthRequest:
    url: str
    state: str
    nonce: str
    code_verifier: str


@dataclass
class User:
    sub: str
    email: str = ""
    name: str = ""
    roles: set[str] = field(default_factory=set)

    def has(self, role: str) -> bool:
        return role in self.roles

    def to_dict(self) -> dict[str, Any]:
        return {"sub": self.sub, "email": self.email, "name": self.name, "roles": sorted(self.roles)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> User:
        return cls(sub=data["sub"], email=data.get("email", ""), name=data.get("name", ""), roles=set(data.get("roles", [])))


def roles_from_claims(claims: dict[str, Any], settings: OIDCSettings) -> set[str]:
    groups = claims.get(settings.groups_claim) or []
    if isinstance(groups, str):
        groups = [groups]
    roles = {"employee"}
    if settings.reviewer_group in groups:
        roles.add("reviewer")
    if settings.admin_group in groups:
        roles |= {"admin", "reviewer"}
    return roles


class OIDCClient:
    def __init__(self, settings: OIDCSettings, http: HttpTransport | None = None, leeway: int = 60):
        if not settings.enabled:
            raise AuthError("OIDC is not configured")
        self.settings = settings
        self.http = http or HttpxTransport()
        self.leeway = leeway
        self._lock = threading.Lock()
        self._metadata: tuple[float, dict[str, Any]] | None = None
        self._jwks: tuple[float, jwt.PyJWKSet] | None = None
        self._last_forced_refresh = 0.0

    # Discovery and keys.

    def metadata(self) -> dict[str, Any]:
        with self._lock:
            if self._metadata and time.monotonic() - self._metadata[0] < 3600:
                return self._metadata[1]
        url = self.settings.discovery_url or f"{self.settings.issuer}/.well-known/openid-configuration"
        meta = self.http.get_json(url)
        if meta.get("issuer", "").rstrip("/") != self.settings.issuer:
            raise AuthError("discovery document issuer does not match OIDC_ISSUER")
        with self._lock:
            self._metadata = (time.monotonic(), meta)
        return meta

    def _jwk_set(self, force: bool = False) -> jwt.PyJWKSet:
        with self._lock:
            fresh = self._jwks and time.monotonic() - self._jwks[0] < 600
            if fresh and not force:
                return self._jwks[1]
        keys = jwt.PyJWKSet.from_dict(self.http.get_json(self.metadata()["jwks_uri"]))
        with self._lock:
            self._jwks = (time.monotonic(), keys)
        return keys

    def _signing_key(self, kid: str | None) -> Any:
        def find(keyset: jwt.PyJWKSet):
            for key in keyset.keys:
                if kid is None or key.key_id == kid:
                    return key
            return None

        key = find(self._jwk_set())
        if key is None and time.monotonic() - self._last_forced_refresh > 60:
            # The provider may have rotated keys; refetch once, then rate-limit.
            self._last_forced_refresh = time.monotonic()
            key = find(self._jwk_set(force=True))
        if key is None:
            raise AuthError("token signed with an unknown key")
        return key.key

    # Login flow.

    def authorization_request(self) -> AuthRequest:
        verifier, challenge = pkce_pair()
        state = secrets.token_urlsafe(24)
        nonce = secrets.token_urlsafe(24)
        params = {
            "response_type": "code",
            "client_id": self.settings.client_id,
            "redirect_uri": self.settings.redirect_uri,
            "scope": self.settings.scopes,
            "state": state,
            "nonce": nonce,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
        url = f"{self.metadata()['authorization_endpoint']}?{urlencode(params)}"
        return AuthRequest(url=url, state=state, nonce=nonce, code_verifier=verifier)

    def exchange_code(self, code: str, code_verifier: str) -> dict[str, Any]:
        data = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": self.settings.redirect_uri,
            "client_id": self.settings.client_id,
            "code_verifier": code_verifier,
        }
        auth = (self.settings.client_id, self.settings.client_secret) if self.settings.client_secret else None
        tokens = self.http.post_form(self.metadata()["token_endpoint"], data, auth=auth)
        if "id_token" not in tokens:
            raise AuthError("token response has no id_token")
        return tokens

    # Token checks.

    def verify(self, token: str, *, audience: str, nonce: str | None = None) -> dict[str, Any]:
        try:
            header = jwt.get_unverified_header(token)
        except jwt.PyJWTError as exc:
            raise AuthError("malformed token") from exc
        alg = header.get("alg")
        if alg not in ALLOWED_ALGS:
            raise AuthError(f"algorithm {alg!r} is not allowed")
        key = self._signing_key(header.get("kid"))
        try:
            claims = jwt.decode(
                token,
                key=key,
                algorithms=[alg],
                audience=audience,
                issuer=self.settings.issuer,
                leeway=self.leeway,
                options={"require": ["exp", "iat", "iss", "aud", "sub"]},
            )
        except jwt.PyJWTError as exc:
            raise AuthError(f"token rejected: {exc}") from exc
        if nonce is not None and not secrets.compare_digest(str(claims.get("nonce", "")), nonce):
            raise AuthError("nonce mismatch")
        return claims

    def user_from_claims(self, claims: dict[str, Any]) -> User:
        return User(
            sub=claims["sub"],
            email=claims.get("email", ""),
            name=claims.get("name", "") or claims.get("email", ""),
            roles=roles_from_claims(claims, self.settings),
        )
