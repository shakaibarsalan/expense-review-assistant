"""Live providers for recording eval answers."""

from __future__ import annotations

import os

from claimreview.llm.types import LLMProvider


def live_provider(kind: str) -> LLMProvider:
    """kind: 'live' = any OpenAI-compatible endpoint (free tiers), 'bedrock' = Claude on Bedrock."""
    if kind == "bedrock":
        from claimreview.llm.bedrock import BedrockConverseProvider

        return BedrockConverseProvider(
            os.environ.get("BEDROCK_MODEL_ID", "global.anthropic.claude-opus-5-5"),
            region=os.environ.get("AWS_REGION", "us-east-1"),
        )
    from claimreview.llm.openai_compat import OpenAICompatProvider

    return OpenAICompatProvider(
        base_url=os.environ.get("OPENAI_BASE_URL", "https://api.groq.com/openai/v1"),
        model=os.environ.get("OPENAI_MODEL", "openai/gpt-oss-120b"),
        api_key=os.environ.get("OPENAI_API_KEY"),
        reasoning_effort=os.environ.get("OPENAI_REASONING_EFFORT", "low") or None,
    )
