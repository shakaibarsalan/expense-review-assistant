from typing import Any, TypeVar

from flask import current_app, request
from pydantic import BaseModel

from ..errors import ApiError

T = TypeVar("T", bound=BaseModel)


def ext() -> Any:
    return current_app.extensions["claimreview"]


def parse_body(model_cls: type[T], context: dict[str, Any] | None = None) -> T:
    """Validate the JSON body. Bad JSON is a 400; a body that fails validation is a 422."""
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise ApiError(400, "invalid_json", "Send a JSON object with Content-Type: application/json.")
    return model_cls.model_validate(body, context=context)
