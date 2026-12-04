"""Secret lookup: environment first, then AWS Secrets Manager.

On ECS the task definition injects secrets as environment variables (the
`secrets` block with `valueFrom`), so most deployments never reach the
Secrets Manager branch. It exists for running the container somewhere that
can't inject them: set APP_SECRETS_ID to the name or ARN of one JSON secret
and every key in it becomes available here.

Nothing in this repo has a secret value in code. Tests use throwaway values.
"""

from __future__ import annotations

import json
import os
import threading
from typing import Any

_lock = threading.Lock()
_bundle: dict[str, str] | None = None


def _load_bundle(client: Any | None = None) -> dict[str, str]:
    global _bundle
    with _lock:
        if _bundle is not None:
            return _bundle
        secret_id = os.environ.get("APP_SECRETS_ID")
        if not secret_id:
            _bundle = {}
            return _bundle
        if client is None:
            import boto3

            client = boto3.client("secretsmanager", region_name=os.environ.get("AWS_REGION"))
        raw = client.get_secret_value(SecretId=secret_id)["SecretString"]
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("APP_SECRETS_ID must point to a JSON object secret")
        _bundle = {str(k): str(v) for k, v in data.items()}
        return _bundle


def get_secret(name: str, default: str | None = None, *, client: Any | None = None) -> str | None:
    """Return a secret by name. Env var wins; the Secrets Manager bundle is the fallback."""
    value = os.environ.get(name)
    if value:
        return value
    return _load_bundle(client).get(name, default)


def reset_cache() -> None:
    """For tests."""
    global _bundle
    with _lock:
        _bundle = None
