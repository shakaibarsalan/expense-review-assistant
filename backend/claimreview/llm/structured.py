"""Structured output through a forced tool call, validated with Pydantic, one retry.

The model is offered exactly one tool whose input schema is the Pydantic
model's JSON schema, and toolChoice forces that tool where the model allows
it. The tool input is validated; if it fails, the validation errors go back
as an error toolResult for that toolUseId and the model gets one more try.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from .types import ConverseRequest, ConverseResponse, LLMProvider, ToolSpec

T = TypeVar("T", bound=BaseModel)


def inline_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Replace $ref with the definitions they point to. Some tool APIs don't follow $ref."""
    schema = copy.deepcopy(schema)
    defs = schema.pop("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                name = node["$ref"].split("/")[-1]
                merged = {**walk(defs[name]), **{k: v for k, v in node.items() if k != "$ref"}}
                return merged
            return {k: walk(v) for k, v in node.items() if k != "title"}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


def pydantic_tool(name: str, description: str, model_cls: type[BaseModel]) -> ToolSpec:
    return ToolSpec(name=name, description=description, input_schema=inline_refs(model_cls.model_json_schema()))


def _error_text(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors(include_url=False):
        loc = ".".join(str(p) for p in err["loc"]) or "(root)"
        parts.append(f"{loc}: {err['msg']}")
    return "; ".join(parts[:10])


@dataclass
class StructuredResult(Generic[T]):
    value: T
    attempts: int
    usage: dict[str, int]
    response: ConverseResponse


class StructuredOutputError(RuntimeError):
    def __init__(self, errors: list[str]):
        super().__init__("structured output failed after retry: " + " | ".join(errors))
        self.errors = errors


def _add_usage(total: dict[str, int], usage: dict[str, int]) -> None:
    for k, v in usage.items():
        total[k] = total.get(k, 0) + int(v)


def call_structured(
    provider: LLMProvider,
    *,
    system: str,
    user_content: list[dict[str, Any]],
    tool: ToolSpec,
    model_cls: type[T],
    max_tokens: int = 1024,
    max_attempts: int = 2,
) -> StructuredResult[T]:
    system = f"{system}\n\nReply only by calling the {tool.name} tool, exactly once."
    messages: list[dict[str, Any]] = [{"role": "user", "content": user_content}]
    errors: list[str] = []
    usage: dict[str, int] = {}
    for attempt in range(1, max_attempts + 1):
        resp = provider.converse(
            ConverseRequest(
                system=system,
                messages=messages,
                tools=[tool],
                tool_choice={"tool": {"name": tool.name}},
                max_tokens=max_tokens,
            )
        )
        _add_usage(usage, resp.usage)
        uses = resp.tool_uses()
        mine = [u for u in uses if u["name"] == tool.name]
        if not mine:
            errors.append(f"attempt {attempt}: no {tool.name} call (stop reason {resp.stop_reason})")
            feedback: list[dict[str, Any]] = [
                {"toolResult": {"toolUseId": u["toolUseId"], "status": "error", "content": [{"text": "Unknown tool."}]}}
                for u in uses
            ]
            feedback.append({"text": f"You did not call {tool.name}. Call it now with the complete input."})
        else:
            use = mine[0]
            try:
                value = model_cls.model_validate(use["input"])
            except ValidationError as exc:
                detail = _error_text(exc)
                errors.append(f"attempt {attempt}: {detail}")
                feedback = [
                    {
                        "toolResult": {
                            "toolUseId": u["toolUseId"],
                            "status": "error",
                            "content": [
                                {"text": f"Input did not match the schema: {detail}. Call {tool.name} again with corrected input."}
                                if u is use
                                else {"text": "Ignored: call the tool once."}
                            ],
                        }
                    }
                    for u in uses
                ]
            else:
                return StructuredResult(value=value, attempts=attempt, usage=usage, response=resp)
        messages = [*messages, resp.as_message(), {"role": "user", "content": feedback}]
    raise StructuredOutputError(errors)
