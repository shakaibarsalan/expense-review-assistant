"""Provider-neutral request and response types.

They use the shape of the Bedrock Converse API (messages made of content
blocks: text, toolUse, toolResult) because Bedrock is the production target.
Other providers translate to and from this shape.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}


@dataclass
class ConverseRequest:
    system: str
    messages: list[dict[str, Any]]
    tools: list[ToolSpec] = field(default_factory=list)
    # Converse toolChoice: {"auto": {}}, {"any": {}} or {"tool": {"name": "..."}}
    tool_choice: dict[str, Any] | None = None
    max_tokens: int = 1024

    def canonical(self) -> dict[str, Any]:
        """Everything that should change a recorded answer. Used as the cassette key."""
        return {
            "system": self.system,
            "messages": self.messages,
            "tools": [t.as_dict() for t in self.tools],
            "tool_choice": self.tool_choice,
            "max_tokens": self.max_tokens,
        }


@dataclass
class ConverseResponse:
    stop_reason: str  # end_turn | tool_use | max_tokens | ...
    content: list[dict[str, Any]]
    usage: dict[str, int] = field(default_factory=dict)
    model: str = ""

    def tool_uses(self) -> list[dict[str, Any]]:
        return [b["toolUse"] for b in self.content if "toolUse" in b]

    def text(self) -> str:
        return "".join(b["text"] for b in self.content if "text" in b).strip()

    def as_message(self) -> dict[str, Any]:
        # Pass blocks back unchanged (reasoning blocks included); an empty
        # assistant turn is invalid in Converse, so put a placeholder in.
        return {"role": "assistant", "content": self.content or [{"text": "(no reply)"}]}

    def to_dict(self) -> dict[str, Any]:
        return {"stop_reason": self.stop_reason, "content": self.content, "usage": self.usage, "model": self.model}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConverseResponse:
        return cls(
            stop_reason=data["stop_reason"],
            content=data["content"],
            usage=data.get("usage", {}),
            model=data.get("model", ""),
        )


class LLMError(RuntimeError):
    def __init__(self, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


class LLMProvider(Protocol):
    name: str
    model: str
    supports_forced_tool_choice: bool

    def converse(self, request: ConverseRequest) -> ConverseResponse: ...
