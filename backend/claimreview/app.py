"""Flask app factory."""

from __future__ import annotations

import logging
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from flask import Flask, send_from_directory

from .config import Settings
from .errors import ApiError, register_error_handlers
from .llm.factory import build_provider
from .rag.index import PolicyIndex
from .review.assistant import PolicyAssistant
from .review.judge import Judge
from .review.policy import PolicyConfig
from .review.service import ReviewService
from .store.base import AiSettings

STATIC_DIR = Path(__file__).parent / "static"
_UNSET: Any = object()


def build_embedder(settings: Settings):
    if settings.embedder == "lsa":
        return None  # PolicyIndex default
    if settings.embedder == "bge-small":
        from .rag.embed import FastEmbedEmbedder

        return FastEmbedEmbedder()
    if settings.embedder == "titan":
        from .rag.embed import BedrockTitanEmbedder

        return BedrockTitanEmbedder(region=settings.aws_region)
    raise ValueError(f"unknown EMBEDDER {settings.embedder!r}")


def build_repo(settings: Settings):
    if settings.storage == "memory":
        from .store.memory import MemoryRepository

        return MemoryRepository()
    if settings.storage == "dynamodb":
        from .store.dynamo import DynamoRepository

        return DynamoRepository(settings.dynamodb_table, region=settings.aws_region, endpoint_url=settings.dynamodb_endpoint)
    raise ValueError(f"unknown STORAGE {settings.storage!r}")


def create_app(
    settings: Settings | None = None,
    *,
    repo: Any = None,
    provider: Any = _UNSET,
    oidc_http: Any = None,
) -> Flask:
    settings = settings or Settings.from_env()
    app = Flask(__name__, static_folder=None)
    app.config.update(
        SECRET_KEY=settings.secret_key or "dev-only-not-secret",
        MAX_CONTENT_LENGTH=64 * 1024,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=settings.session_cookie_secure,
        SESSION_COOKIE_NAME="er_session",
        PERMANENT_SESSION_LIFETIME=timedelta(hours=8),
    )
    # Keep JSON keys in model order: the form renders fields in schema order.
    app.json.sort_keys = False
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    policy = PolicyConfig.load()
    index = PolicyIndex.from_markdown(settings.policy_path, embedder=build_embedder(settings))
    repo = repo if repo is not None else build_repo(settings)
    provider = build_provider(settings) if provider is _UNSET else provider
    judge = Judge(provider, index) if provider is not None else None
    service = ReviewService(
        repo,
        policy,
        judge,
        defaults=AiSettings(ai_enabled=settings.ai_enabled_default, shadow_mode=settings.shadow_mode_default),
    )
    oidc = None
    if settings.oidc.enabled:
        from .auth.oidc import OIDCClient

        oidc = OIDCClient(settings.oidc, http=oidc_http)

    app.extensions["claimreview"] = SimpleNamespace(
        settings=settings,
        repo=repo,
        policy=policy,
        policy_index=index,
        provider=provider,
        service=service,
        assistant=PolicyAssistant(provider, index, policy) if provider is not None else None,
        oidc=oidc,
    )
    register_error_handlers(app)

    from .api import admin, auth, claims, health, review
    from .api import policy as policy_api

    for module in (health, auth, claims, review, admin, policy_api):
        app.register_blueprint(module.bp)

    @app.after_request
    def _security_headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "same-origin")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'",
        )
        return resp

    # The built React app, when the Docker image copied it in.
    if (STATIC_DIR / "index.html").exists():

        @app.get("/", defaults={"path": ""})
        @app.get("/<path:path>")
        def spa(path: str):
            if path.startswith(("api/", "auth/")):
                raise ApiError(404, "not_found", "No such endpoint.")
            if path and (STATIC_DIR / path).is_file():
                return send_from_directory(STATIC_DIR, path)
            return send_from_directory(STATIC_DIR, "index.html")

    return app
