import secrets
import time

from flask import Blueprint, current_app, jsonify, redirect, request, session

from ..auth.guard import current_user, start_session
from ..auth.oidc import AuthError
from ..errors import ApiError

bp = Blueprint("auth", __name__, url_prefix="/auth")


def _oidc():
    oidc = current_app.extensions["claimreview"].oidc
    if oidc is None:
        raise ApiError(503, "oidc_not_configured", "Set OIDC_ISSUER and OIDC_CLIENT_ID.")
    return oidc


@bp.get("/login")
def login():
    req = _oidc().authorization_request()
    session.clear()
    session["oidc"] = {"state": req.state, "nonce": req.nonce, "verifier": req.code_verifier, "t": int(time.time())}
    return redirect(req.url)


@bp.get("/callback")
def callback():
    oidc = _oidc()
    pending = session.pop("oidc", None)
    if request.args.get("error"):
        raise ApiError(400, "login_failed", request.args.get("error_description") or request.args["error"])
    if not pending or time.time() - pending["t"] > 600:
        raise ApiError(400, "login_expired", "Start the sign-in again.")
    if not secrets.compare_digest(request.args.get("state", ""), pending["state"]):
        raise ApiError(400, "state_mismatch", "Sign-in state did not match.")
    code = request.args.get("code")
    if not code:
        raise ApiError(400, "no_code", "No authorization code returned.")
    try:
        tokens = oidc.exchange_code(code, pending["verifier"])
        claims = oidc.verify(tokens["id_token"], audience=oidc.settings.client_id, nonce=pending["nonce"])
    except AuthError as exc:
        raise ApiError(401, "login_failed", str(exc)) from exc
    # The session lives no longer than the ID token, capped at 8 hours.
    start_session(oidc.user_from_claims(claims), min(int(claims["exp"]), int(time.time()) + 8 * 3600))
    return redirect(oidc.settings.post_login_redirect)


@bp.get("/me")
def me():
    user = current_user()
    if user is None:
        raise ApiError(401, "unauthorized", "Not signed in.")
    return jsonify({"user": user.to_dict(), "csrf_token": session.get("csrf")})


@bp.post("/logout")
def logout():
    session.clear()
    end = None
    oidc = current_app.extensions["claimreview"].oidc
    if oidc is not None:
        end = oidc.metadata().get("end_session_endpoint")
    return jsonify({"ok": True, "end_session_endpoint": end})
