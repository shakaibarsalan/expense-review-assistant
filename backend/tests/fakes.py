"""Test doubles."""

from __future__ import annotations

from claimreview.llm.types import ConverseRequest, ConverseResponse


class ScriptedProvider:
    """Returns queued responses in order and keeps every request it was sent."""

    name = "scripted"
    model = "scripted-model"
    supports_forced_tool_choice = True

    def __init__(self, responses: list[ConverseResponse]):
        self.responses = list(responses)
        self.requests: list[ConverseRequest] = []

    def converse(self, request: ConverseRequest) -> ConverseResponse:
        self.requests.append(request)
        if not self.responses:
            raise AssertionError("ScriptedProvider ran out of responses")
        return self.responses.pop(0)


def tool_use_response(name: str, payload: dict, tool_use_id: str = "tooluse_1") -> ConverseResponse:
    return ConverseResponse(
        stop_reason="tool_use",
        content=[{"toolUse": {"toolUseId": tool_use_id, "name": name, "input": payload}}],
        usage={"inputTokens": 100, "outputTokens": 20, "totalTokens": 120},
    )


def assessment_payload(personal=0.05, mismatch=0.05, vague=0.05, suggested=None, refs=("never-reimbursed-1",)) -> dict:
    return {
        "personal_expense": {"likelihood": personal, "reason": "The purpose names a client project."},
        "category_mismatch": {"likelihood": mismatch, "reason": "The items fit the chosen category."},
        "vague_purpose": {"likelihood": vague, "reason": "It says what was bought and why."},
        "suggested_category": suggested,
        "policy_refs": list(refs),
    }
