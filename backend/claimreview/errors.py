"""JSON error responses. Validation errors come back as 422 with one entry per field."""

from __future__ import annotations

from typing import Any

from flask import Flask, jsonify
from pydantic import ValidationError
from werkzeug.exceptions import HTTPException


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, details: Any = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.details = details


def validation_details(exc: ValidationError) -> list[dict[str, Any]]:
    out = []
    for err in exc.errors(include_url=False, include_input=False):
        out.append(
            {
                "field": ".".join(str(p) for p in err["loc"]) or "__root__",
                "message": err["msg"],
                "type": err["type"],
            }
        )
    return out


def register_error_handlers(app: Flask) -> None:
    @app.errorhandler(ValidationError)
    def _validation(exc: ValidationError):
        body = {
            "error": "validation_error",
            "message": "The request body did not pass validation.",
            "fields": validation_details(exc),
        }
        return jsonify(body), 422

    @app.errorhandler(ApiError)
    def _api_error(exc: ApiError):
        body = {"error": exc.code, "message": exc.message}
        if exc.details is not None:
            body["details"] = exc.details
        return jsonify(body), exc.status

    @app.errorhandler(HTTPException)
    def _http(exc: HTTPException):
        return jsonify({"error": exc.name.lower().replace(" ", "_"), "message": exc.description}), exc.code

    @app.errorhandler(Exception)
    def _unhandled(exc: Exception):  # pragma: no cover - last resort
        app.logger.exception("unhandled error")
        return jsonify({"error": "internal_error", "message": "Something went wrong."}), 500
