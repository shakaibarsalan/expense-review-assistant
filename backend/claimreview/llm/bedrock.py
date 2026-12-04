"""Claude on Amazon Bedrock through the Converse API (boto3 bedrock-runtime).

Model IDs are inference profile IDs, for example
`global.anthropic.claude-opus-5-5` or `us.anthropic.claude-haiku-5-5`.

Forced tool choice: Claude Opus 5.5, Sonnet 5.5 and the Fable/Mythos 5.1+
models return a 400 for `toolChoice` of `tool` or `any`. For those the
provider sends `auto`, and the structured-output layer tells the model which
tool to call and validates the result (with one retry). Older models, Haiku
5.5 included, get the forced choice as asked.
"""

from __future__ import annotations

from typing import Any

from botocore.config import Config
from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    EndpointConnectionError,
    ReadTimeoutError,
)

from .types import ConverseRequest, ConverseResponse, LLMError

NO_FORCED_TOOL_CHOICE = (
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "claude-fable-5-1",
    "claude-fable-5-2",
    "claude-mythos-5-1",
    "claude-mythos-5-2",
)
RETRYABLE_CODES = {"ThrottlingException", "ServiceUnavailableException", "ModelNotReadyException", "InternalServerException"}


def supports_forced_tool_choice(model_id: str) -> bool:
    return not any(name in model_id for name in NO_FORCED_TOOL_CHOICE)


class BedrockConverseProvider:
    name = "bedrock"

    def __init__(self, model_id: str, *, client: Any = None, region: str | None = None):
        self.model = model_id
        self.supports_forced_tool_choice = supports_forced_tool_choice(model_id)
        if client is None:
            import boto3

            client = boto3.client(
                "bedrock-runtime",
                region_name=region,
                config=Config(retries={"mode": "adaptive", "max_attempts": 5}, read_timeout=120),
            )
        self.client = client

    def _tool_config(self, request: ConverseRequest) -> dict[str, Any]:
        choice = request.tool_choice or {"auto": {}}
        if ("tool" in choice or "any" in choice) and not self.supports_forced_tool_choice:
            choice = {"auto": {}}
        return {
            "tools": [
                {"toolSpec": {"name": t.name, "description": t.description, "inputSchema": {"json": t.input_schema}}}
                for t in request.tools
            ],
            "toolChoice": choice,
        }

    def build_kwargs(self, request: ConverseRequest) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "modelId": self.model,
            "messages": request.messages,
            "inferenceConfig": {"maxTokens": request.max_tokens},
        }
        if request.system:
            kwargs["system"] = [{"text": request.system}]
        if request.tools:
            kwargs["toolConfig"] = self._tool_config(request)
        return kwargs

    def converse(self, request: ConverseRequest) -> ConverseResponse:
        try:
            resp = self.client.converse(**self.build_kwargs(request))
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            raise LLMError(f"bedrock {code}: {exc}", retryable=code in RETRYABLE_CODES) from exc
        except (EndpointConnectionError, ReadTimeoutError) as exc:
            raise LLMError(f"bedrock connection: {exc}", retryable=True) from exc
        except BotoCoreError as exc:  # missing credentials, bad config
            raise LLMError(f"bedrock: {exc}") from exc
        usage = resp.get("usage", {})
        return ConverseResponse(
            stop_reason=resp["stopReason"],
            content=resp["output"]["message"]["content"],
            usage={k: usage[k] for k in ("inputTokens", "outputTokens", "totalTokens") if k in usage},
            model=self.model,
        )
