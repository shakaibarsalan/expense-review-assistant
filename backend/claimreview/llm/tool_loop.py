"""A plain tool-use loop over the Converse shape.

While the model stops with `tool_use`, run every requested tool and send all
results back in one user message, each toolResult carrying the toolUseId it
answers. Stop when the model ends its turn or the turn budget runs out.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError

from .types import ConverseRequest, ConverseResponse, LLMProvider, ToolSpec


class ToolInputError(ValueError):
    pass


@dataclass
class Tool:
    spec: ToolSpec
    fn: Callable[[dict[str, Any]], dict[str, Any] | str]
    input_model: type[BaseModel] | None = None

    def run(self, raw: dict[str, Any]) -> dict[str, Any] | str:
        args = raw
        if self.input_model is not None:
            try:
                args = self.input_model.model_validate(raw).model_dump()
            except ValidationError as exc:
                raise ToolInputError(str(exc)) from exc
        return self.fn(args)


@dataclass
class ToolCall:
    name: str
    input: dict[str, Any]
    output: Any
    is_error: bool


@dataclass
class LoopResult:
    response: ConverseResponse
    messages: list[dict[str, Any]]
    calls: list[ToolCall] = field(default_factory=list)
    turns: int = 0
    usage: dict[str, int] = field(default_factory=dict)


class ToolLoopError(RuntimeError):
    pass


def run_tool_loop(
    provider: LLMProvider,
    *,
    system: str,
    messages: list[dict[str, Any]],
    tools: list[Tool],
    max_turns: int = 5,
    max_tokens: int = 1024,
) -> LoopResult:
    by_name = {t.spec.name: t for t in tools}
    specs = [t.spec for t in tools]
    messages = list(messages)
    calls: list[ToolCall] = []
    usage: dict[str, int] = {}
    for turn in range(1, max_turns + 1):
        resp = provider.converse(
            ConverseRequest(system=system, messages=list(messages), tools=specs, tool_choice={"auto": {}}, max_tokens=max_tokens)
        )
        for k, v in resp.usage.items():
            usage[k] = usage.get(k, 0) + int(v)
        messages.append(resp.as_message())
        if resp.stop_reason != "tool_use":
            return LoopResult(response=resp, messages=messages, calls=calls, turns=turn, usage=usage)

        results: list[dict[str, Any]] = []
        for use in resp.tool_uses():
            tool = by_name.get(use["name"])
            try:
                if tool is None:
                    raise ToolInputError(f"unknown tool {use['name']!r}")
                output = tool.run(use["input"])
                is_error = False
            except ToolInputError as exc:
                output, is_error = f"Invalid input: {exc}", True
            calls.append(ToolCall(name=use["name"], input=use["input"], output=output, is_error=is_error))
            content = [{"json": output}] if isinstance(output, dict) else [{"text": str(output)}]
            results.append(
                {"toolResult": {"toolUseId": use["toolUseId"], "content": content, "status": "error" if is_error else "success"}}
            )
        if turn == max_turns - 1:
            results.append({"text": "That was the last tool call you can make. Answer now from what you have."})
        messages.append({"role": "user", "content": results})
    raise ToolLoopError(f"model still wanted tools after {max_turns} turns")
