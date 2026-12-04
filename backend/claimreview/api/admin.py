from flask import Blueprint, jsonify

from ..auth.guard import current_user, require
from ..review.judge import PROMPT_VERSION
from ..schemas import AiSettingsIn
from .common import ext, parse_body

bp = Blueprint("admin", __name__, url_prefix="/api/admin")


def _settings_payload():
    e = ext()
    s = e.service.ai_settings()
    return {
        "ai_enabled": s.ai_enabled,
        "shadow_mode": s.shadow_mode,
        "updated_by": s.updated_by,
        "updated_at": s.updated_at.isoformat() if s.updated_at else None,
        "provider": e.provider.name if e.provider else None,
        "model": e.provider.model if e.provider else None,
        "prompt_version": PROMPT_VERSION,
        "thresholds": dict(e.service.thresholds.values),
    }


@bp.get("/ai")
@require("reviewer")
def get_ai():
    return jsonify(_settings_payload())


@bp.put("/ai")
@require("admin")
def put_ai():
    """The kill switch and the shadow-mode switch. Stored, so every task sees it within seconds."""
    body = parse_body(AiSettingsIn)
    ext().service.update_ai_settings(ai_enabled=body.ai_enabled, shadow_mode=body.shadow_mode, actor=current_user().sub)
    return jsonify(_settings_payload())


@bp.get("/shadow-stats")
@require("reviewer")
def shadow_stats():
    return jsonify({"settings": _settings_payload(), "stats": ext().service.shadow_stats()})
