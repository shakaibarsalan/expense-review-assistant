from flask import Blueprint, jsonify, request

from ..auth.guard import require
from ..errors import ApiError
from ..llm.tool_loop import ToolLoopError
from ..llm.types import LLMError
from ..schemas import PolicyQuestionIn
from .common import ext, parse_body

bp = Blueprint("policy", __name__, url_prefix="/api/policy")


@bp.get("/search")
@require()
def search():
    """Retrieval only, no model: the excerpts hybrid search returns for a query."""
    q = (request.args.get("q") or "").strip()
    if len(q) < 2:
        raise ApiError(422, "validation_error", "q must be at least 2 characters.")
    k = min(max(int(request.args.get("k", 5)), 1), 10)
    hits = ext().policy_index.search(q, k=k)
    return jsonify(
        {
            "results": [
                {"id": h.chunk.id, "section": h.chunk.section, "text": h.chunk.text, "score": h.score, "bm25_rank": h.bm25_rank, "vector_rank": h.vector_rank}
                for h in hits
            ]
        }
    )


@bp.post("/ask")
@require()
def ask():
    body = parse_body(PolicyQuestionIn)
    e = ext()
    if e.assistant is None or not e.service.ai_settings().ai_enabled:
        raise ApiError(503, "ai_unavailable", "The AI assistant is switched off. Use /api/policy/search instead.")
    try:
        answer = e.assistant.ask(body.question)
    except (LLMError, ToolLoopError) as exc:
        raise ApiError(502, "model_error", "The model did not answer. Try again, or search the handbook.") from exc
    return jsonify(
        {
            "answer": answer.answer,
            "citations": [{"id": c.id, "section": c.section, "text": c.text} for c in answer.citations],
            "unverified_citations": answer.unverified,
            "tools_used": [{"name": c.name, "input": c.input, "error": c.is_error} for c in answer.tool_calls],
            "turns": answer.turns,
        }
    )
