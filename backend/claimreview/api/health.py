from flask import Blueprint, current_app, jsonify

from .. import __version__

bp = Blueprint("health", __name__)


@bp.get("/healthz")
def healthz():
    """Liveness for the ECS/ALB health check. No dependencies touched."""
    return jsonify({"status": "ok", "version": __version__})


@bp.get("/readyz")
def readyz():
    """Readiness: the store answers and the policy index is loaded."""
    ext = current_app.extensions["claimreview"]
    ext.repo.ping()
    return jsonify({"status": "ready", "policy_chunks": len(ext.policy_index.chunks)})
