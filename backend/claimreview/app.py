"""Flask app factory."""

from __future__ import annotations

import logging
from types import SimpleNamespace

from flask import Flask

from .config import Settings
from .errors import register_error_handlers


def create_app(settings: Settings | None = None, **overrides) -> Flask:
    settings = settings or Settings.from_env()
    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=settings.secret_key or "dev-only-not-secret",
        JSON_SORT_KEYS=False,
        MAX_CONTENT_LENGTH=64 * 1024,
    )
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    app.extensions["claimreview"] = SimpleNamespace(settings=settings, **overrides)
    register_error_handlers(app)

    from .api.health import bp as health_bp

    app.register_blueprint(health_bp)
    return app
