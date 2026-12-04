"""Policy questions answered by the model with tools and citations.

This is the tool-use loop in action: the model decides when to search the
handbook and when to look up an exact limit, then answers with [chunk-id]
citations. Citations are checked against what the tools actually returned;
anything else is reported as unverified and not shown as a source.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from ..llm.tool_loop import Tool, ToolCall, run_tool_loop
from ..llm.types import LLMProvider, ToolSpec
from ..rag.index import PolicyIndex
from ..schemas import Category
from .policy import PolicyConfig

ASSISTANT_SYSTEM = """You answer employees' questions about the expense policy of Larkspur Systems.

Search the handbook with search_policy before you answer; use get_category_limit when the question is about an amount. Answer in one to four plain sentences. After each statement, cite the excerpt it comes from in square brackets, like [meals-1]. Cite only IDs that search_policy returned. If the handbook does not answer the question, say so and suggest asking the finance team."""

CHUNK_ID = r"[a-z0-9]+(?:-[a-z0-9]+)*-\d+"
# One ID per bracket, or several separated by commas: [meals-1] or [meals-1, meals-2].
CITATION = re.compile(rf"\[\s*({CHUNK_ID}(?:\s*,\s*{CHUNK_ID})*)\s*\]")


def cited_ids(text: str) -> list[str]:
    ids = [cid.strip() for group in CITATION.findall(text) for cid in group.split(",")]
    return list(dict.fromkeys(ids))


class SearchInput(BaseModel):
    query: str = Field(min_length=2, max_length=200)
    k: int = Field(default=4, ge=1, le=6)


class LimitInput(BaseModel):
    category: Category


@dataclass
class Citation:
    id: str
    section: str
    text: str


@dataclass
class PolicyAnswer:
    answer: str
    citations: list[Citation]
    unverified: list[str]
    tool_calls: list[ToolCall] = field(default_factory=list)
    turns: int = 0
    status: Literal["ok", "no_answer"] = "ok"


class PolicyAssistant:
    def __init__(self, provider: LLMProvider, index: PolicyIndex, policy: PolicyConfig):
        self.provider = provider
        self.index = index
        self.policy = policy
        self.tools = [
            Tool(
                ToolSpec(
                    "search_policy",
                    "Search the expense handbook. Returns the most relevant excerpts with their IDs.",
                    {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "What to look for, in plain words."},
                            "k": {"type": "integer", "minimum": 1, "maximum": 6, "description": "How many excerpts (default 4)."},
                        },
                        "required": ["query"],
                    },
                ),
                self._search,
                SearchInput,
            ),
            Tool(
                ToolSpec(
                    "get_category_limit",
                    "Exact spending limit in PKR for one expense category.",
                    {
                        "type": "object",
                        "properties": {"category": {"type": "string", "enum": list(policy.limits)}},
                        "required": ["category"],
                    },
                ),
                self._limit,
                LimitInput,
            ),
        ]

    def _search(self, args: dict) -> dict:
        hits = self.index.search(args["query"], k=args["k"])
        return {"results": [{"id": h.chunk.id, "section": h.chunk.section, "text": h.chunk.text} for h in hits]}

    def _limit(self, args: dict) -> dict:
        limit = self.policy.limits[args["category"]]
        return {"category": args["category"], "limit_pkr": int(limit.amount_pkr), "per": limit.per}

    def ask(self, question: str) -> PolicyAnswer:
        result = run_tool_loop(
            self.provider,
            system=ASSISTANT_SYSTEM,
            messages=[{"role": "user", "content": [{"text": question}]}],
            tools=self.tools,
            max_turns=4,
        )
        answer = result.response.text()
        seen = {
            r["id"]
            for call in result.calls
            if call.name == "search_policy" and isinstance(call.output, dict)
            for r in call.output["results"]
        }
        cited = cited_ids(answer)
        citations = [Citation(c, self.index.get(c).section, self.index.get(c).text) for c in cited if c in seen and self.index.get(c)]
        unverified = [c for c in cited if c not in seen]
        return PolicyAnswer(
            answer=answer,
            citations=citations,
            unverified=unverified,
            tool_calls=result.calls,
            turns=result.turns,
            status="ok" if answer else "no_answer",
        )
