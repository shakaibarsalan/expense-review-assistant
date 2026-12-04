from flask import Blueprint, jsonify, request

from ..auth.guard import current_user, require
from ..errors import ApiError
from ..review.service import Forbidden, NotFound
from ..schemas import ReviewDecisionIn
from ..store.base import ConflictError
from .common import ext, parse_body

bp = Blueprint("review", __name__, url_prefix="/api/review")


@bp.get("/queue")
@require("reviewer")
def queue():
    limit = min(max(int(request.args.get("limit", 50)), 1), 200)
    records = ext().repo.list_queue(limit=limit)
    settings = ext().service.ai_settings()
    return jsonify(
        {
            "claims": [ext().service.view(r, for_reviewer=True) for r in records],
            "shadow_mode": settings.shadow_mode,
            "ai_enabled": settings.ai_enabled,
        }
    )


@bp.post("/<claim_id>/decision")
@require("reviewer")
def decide(claim_id: str):
    body = parse_body(ReviewDecisionIn)
    try:
        record = ext().service.decide_claim(claim_id, body, reviewer_id=current_user().sub)
    except NotFound as exc:
        raise ApiError(404, "not_found", "No such claim.") from exc
    except Forbidden as exc:
        raise ApiError(403, "forbidden", str(exc)) from exc
    except ConflictError as exc:
        raise ApiError(409, "already_decided", "Someone already decided this claim.") from exc
    return jsonify(ext().service.view(record, for_reviewer=True))
