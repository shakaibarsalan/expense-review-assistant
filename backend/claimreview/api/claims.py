from datetime import UTC, datetime

from flask import Blueprint, jsonify

from ..auth.guard import current_user, require
from ..errors import ApiError
from ..schemas import ClaimIn
from .common import ext, parse_body

bp = Blueprint("claims", __name__, url_prefix="/api/claims")


@bp.get("/schema")
def schema():
    """JSON schema of the claim form. The React form is generated from this."""
    return jsonify(ClaimIn.model_json_schema(mode="validation"))


@bp.post("")
@require()
def submit():
    user = current_user()
    now = datetime.now(UTC)
    claim = parse_body(ClaimIn, context={"today": now.date()})
    record = ext().service.submit(claim, employee_id=user.sub, employee_name=user.name, now=now)
    return jsonify(ext().service.view(record, for_reviewer=False)), 201


@bp.get("/mine")
@require()
def mine():
    user = current_user()
    records = ext().repo.list_for_employee(user.sub)
    return jsonify({"claims": [ext().service.view(r, for_reviewer=False) for r in records]})


@bp.get("/<claim_id>")
@require()
def get_claim(claim_id: str):
    user = current_user()
    record = ext().repo.get_claim(claim_id)
    if record is None:
        raise ApiError(404, "not_found", "No such claim.")
    if user.has("reviewer"):
        return jsonify(ext().service.view(record, for_reviewer=True))
    if record.employee_id != user.sub:
        raise ApiError(404, "not_found", "No such claim.")  # don't reveal other people's claim IDs
    return jsonify(ext().service.view(record, for_reviewer=False))
