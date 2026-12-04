"""Record model responses once, replay them offline.

A cassette is a JSONL file. The first line is metadata (provider, model, when
it was recorded); every other line maps a request key to the response. The
key is a hash of everything in the request that can change the answer:
system prompt, messages, tool schemas, tool choice and max_tokens.

So a prompt, schema or retrieval change produces new keys, replay misses, and
CI fails until someone records again with a live model and the new numbers
pass the baseline. That is the regression test for prompt and model changes.
"""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .types import ConverseRequest, ConverseResponse, LLMError, LLMProvider


def request_key(request: ConverseRequest) -> str:
    blob = json.dumps(request.canonical(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()[:32]


class CassetteMiss(LLMError):
    def __init__(self, key: str, path: Path):
        super().__init__(
            f"no recorded response for request {key} in {path}. The prompt, tools or input "
            "changed since recording; record again with a live model "
            "(python -m evals.run_eval --provider live --record)."
        )
        self.key = key


def _read(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    meta: dict[str, Any] = {}
    entries: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return meta, entries
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "_meta" in row:
            meta = row["_meta"]
        else:
            entries[row["key"]] = row["response"]
    return meta, entries


class ReplayProvider:
    name = "recorded"
    supports_forced_tool_choice = True

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.meta, self.entries = _read(self.path)
        if not self.entries:
            raise LLMError(f"cassette {self.path} is empty or missing")
        self.model = self.meta.get("model", "recorded")
        self.used: set[str] = set()
        self.misses: list[str] = []

    def converse(self, request: ConverseRequest) -> ConverseResponse:
        key = request_key(request)
        data = self.entries.get(key)
        if data is None:
            # Kept as well as raised: callers that turn model errors into a
            # rules-only fallback would otherwise hide a stale cassette.
            self.misses.append(key)
            raise CassetteMiss(key, self.path)
        self.used.add(key)
        return ConverseResponse.from_dict(data)


class RecordingProvider:
    """Wraps a live provider and appends every new response to the cassette."""

    name = "recording"

    def __init__(self, inner: LLMProvider, path: str | Path, *, note: str = ""):
        self.inner = inner
        self.path = Path(path)
        self.model = inner.model
        self.supports_forced_tool_choice = inner.supports_forced_tool_choice
        self.meta, self.entries = _read(self.path)
        self._lock = threading.Lock()
        if not self.meta:
            self.meta = {
                "provider": inner.name,
                "model": inner.model,
                "recorded_at": datetime.now(UTC).strftime("%Y-%m-%d"),
                "note": note,
            }
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"_meta": self.meta}) + "\n")

    def converse(self, request: ConverseRequest) -> ConverseResponse:
        key = request_key(request)
        if key in self.entries:
            return ConverseResponse.from_dict(self.entries[key])
        resp = self.inner.converse(request)
        with self._lock:
            self.entries[key] = resp.to_dict()
            with self.path.open("a") as fh:
                fh.write(json.dumps({"key": key, "response": resp.to_dict()}, ensure_ascii=False) + "\n")
        return resp
