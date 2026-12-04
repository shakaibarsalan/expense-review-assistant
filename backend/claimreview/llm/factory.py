from __future__ import annotations

from ..config import Settings
from .types import LLMProvider


def build_provider(settings: Settings) -> LLMProvider | None:
    kind = settings.llm_provider
    if kind == "none":
        return None
    if kind == "bedrock":
        from .bedrock import BedrockConverseProvider

        return BedrockConverseProvider(settings.bedrock_model_id, region=settings.aws_region)
    if kind == "openai_compat":
        from .openai_compat import OpenAICompatProvider

        return OpenAICompatProvider(
            base_url=settings.openai_base_url,
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            reasoning_effort=settings.openai_reasoning_effort,
        )
    if kind == "recorded":
        from .cassette import ReplayProvider

        return ReplayProvider(settings.cassette_path)
    raise ValueError(f"unknown LLM_PROVIDER {kind!r}")
