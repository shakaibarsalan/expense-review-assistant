"""Any OpenAI-compatible chat completions endpoint (Groq, Gemini's compat API, a local server).

This is the free-tier path for the live demo and for recording the eval
cassettes; Claude on Bedrock is the production target. Requests and responses
are translated from and to the Converse shape in types.py, so the rest of the
code never sees the difference.
"""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

from .types import ConverseRequest, ConverseResponse, LLMError

FINISH_TO_STOP = {"stop": "end_turn", "length": "max_tokens", "content_filter": "content_filtered", "tool_calls": "tool_use"}


def to_openai_messages(system: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{"role": "system", "content": system}] if system else []
    for msg in messages:
        if msg["role"] == "assistant":
            text = "".join(b["text"] for b in msg["content"] if "text" in b)
            calls = []
            for b in msg["content"]:
                if "toolUse" not in b:
                    continue
                call = {
                    "id": b["toolUse"]["toolUseId"],
                    "type": "function",
                    "function": {"name": b["toolUse"]["name"], "arguments": json.dumps(b["toolUse"]["input"])},
                }
                if "openaiExtra" in b:
                    # Provider data that must go back unchanged, such as Gemini's thought_signature.
                    call["extra_content"] = b["openaiExtra"]
                calls.append(call)
            entry: dict[str, Any] = {"role": "assistant", "content": text or None}
            if calls:
                entry["tool_calls"] = calls
            out.append(entry)
            continue
        texts = []
        for block in msg["content"]:
            if "toolResult" in block:
                tr = block["toolResult"]
                parts = [c["text"] if "text" in c else json.dumps(c.get("json")) for c in tr["content"]]
                content = "\n".join(parts)
                if tr.get("status") == "error":
                    content = f"ERROR: {content}"
                out.append({"role": "tool", "tool_call_id": tr["toolUseId"], "content": content})
            elif "text" in block:
                texts.append(block["text"])
        if texts:
            out.append({"role": "user", "content": "\n\n".join(texts)})
    return out


def to_openai_tool_choice(choice: dict[str, Any] | None) -> Any:
    if not choice or "auto" in choice:
        return "auto"
    if "any" in choice:
        return "required"
    return {"type": "function", "function": {"name": choice["tool"]["name"]}}


def from_openai_response(data: dict[str, Any], model: str) -> ConverseResponse:
    choice = data["choices"][0]
    msg = choice["message"]
    content: list[dict[str, Any]] = []
    if msg.get("content"):
        content.append({"text": msg["content"]})
    for call in msg.get("tool_calls") or []:
        raw = call["function"].get("arguments") or "{}"
        try:
            args = json.loads(raw)
        except json.JSONDecodeError:
            args = {"__invalid_json__": raw}
        block: dict[str, Any] = {"toolUse": {"toolUseId": call["id"], "name": call["function"]["name"], "input": args}}
        if call.get("extra_content"):
            block["openaiExtra"] = call["extra_content"]
        content.append(block)
    has_calls = any("toolUse" in b for b in content)
    stop = "tool_use" if has_calls else FINISH_TO_STOP.get(choice.get("finish_reason") or "stop", "end_turn")
    u = data.get("usage") or {}
    usage = {
        "inputTokens": u.get("prompt_tokens", 0),
        "outputTokens": u.get("completion_tokens", 0),
        "totalTokens": u.get("total_tokens", 0),
    }
    return ConverseResponse(stop_reason=stop, content=content, usage=usage, model=model)


def _error_body(resp: httpx.Response) -> dict[str, Any]:
    """The `error` object of an error response. Some servers wrap it in a list."""
    try:
        data = resp.json()
    except ValueError:
        return {}
    if isinstance(data, list):
        data = data[0] if data else {}
    err = data.get("error") if isinstance(data, dict) else None
    return err if isinstance(err, dict) else {}


class OpenAICompatProvider:
    name = "openai_compat"
    supports_forced_tool_choice = True

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None,
        reasoning_effort: str | None = None,
        http: httpx.Client | None = None,
        max_retries: int = 6,
    ):
        if not api_key:
            raise LLMError("OPENAI_API_KEY is not set for the openai_compat provider")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.max_retries = max_retries
        self.http = http or httpx.Client(timeout=90, headers={"Authorization": f"Bearer {api_key}"})

    def build_body(self, request: ConverseRequest) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": to_openai_messages(request.system, request.messages),
            "max_tokens": request.max_tokens,
        }
        if request.tools:
            body["tools"] = [
                {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.input_schema}}
                for t in request.tools
            ]
            body["tool_choice"] = to_openai_tool_choice(request.tool_choice)
        if self.reasoning_effort and "gpt-oss" in self.model:
            body["reasoning_effort"] = self.reasoning_effort
        return body

    def converse(self, request: ConverseRequest) -> ConverseResponse:
        body = self.build_body(request)
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.http.post(f"{self.base_url}/chat/completions", json=body)
            except httpx.HTTPError as exc:
                if attempt == self.max_retries:
                    raise LLMError(f"connection: {exc}", retryable=True) from exc
                time.sleep(2**attempt)
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt == self.max_retries:
                    raise LLMError(f"HTTP {resp.status_code}: {resp.text[:300]}", retryable=True)
                wait = float(resp.headers.get("retry-after") or 2**attempt)
                time.sleep(min(wait, 60))
                continue
            if resp.status_code == 400:
                err = _error_body(resp)
                if err.get("code") == "tool_use_failed":
                    # The model produced a tool call the server could not parse.
                    # Hand it back as text so the caller's validation retry handles it.
                    return ConverseResponse(
                        stop_reason="end_turn",
                        content=[{"text": f"(invalid tool call) {err.get('failed_generation', '')[:2000]}"}],
                        model=self.model,
                    )
            if resp.status_code >= 400:
                raise LLMError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            return from_openai_response(resp.json(), self.model)
        raise LLMError("unreachable")  # pragma: no cover
