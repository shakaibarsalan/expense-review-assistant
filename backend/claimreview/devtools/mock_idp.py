"""A tiny OpenID provider for local development and tests. Not for production.

It implements just enough of OIDC to exercise the real login code: discovery,
/authorize with PKCE (S256 only), /token, and JWKS. Tokens are RS256 with a
key generated at start-up. Pick a user on the sign-in page, or pass
login_hint=<username> to skip the page (tests do this).

    python -m claimreview.devtools.mock_idp      # http://localhost:9000
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import os
import secrets
import time
from typing import Any
from urllib.parse import urlencode

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from flask import Flask, abort, jsonify, redirect, request

USERS: dict[str, dict[str, Any]] = {
    "ayesha": {"sub": "u-ayesha", "name": "Ayesha Khan", "email": "ayesha@larkspur.test", "groups": []},
    "bilal": {"sub": "u-bilal", "name": "Bilal Ahmed", "email": "bilal@larkspur.test", "groups": ["expense-reviewers"]},
    "sana": {"sub": "u-sana", "name": "Sana Malik", "email": "sana@larkspur.test", "groups": ["expense-reviewers", "expense-admins"]},
}


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def create_mock_idp(
    public_url: str = "http://localhost:9000",
    internal_url: str | None = None,
    client_id: str = "expense-review-local",
    redirect_uris: tuple[str, ...] = ("http://localhost:5173/auth/callback", "http://localhost:8080/auth/callback"),
    api_audience: str = "api://expense-review",
    token_ttl: int = 3600,
) -> Flask:
    if os.environ.get("APP_ENV") == "production":
        raise RuntimeError("the mock IdP must not run in production")
    app = Flask(__name__)
    issuer = public_url.rstrip("/")
    backchannel = (internal_url or public_url).rstrip("/")
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    kid = "mock-" + secrets.token_hex(4)
    jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
    jwk.update({"kid": kid, "use": "sig", "alg": "RS256"})
    codes: dict[str, dict[str, Any]] = {}
    app.config["mock"] = {"key": key, "kid": kid, "issuer": issuer, "client_id": client_id, "codes": codes}

    def sign(claims: dict[str, Any]) -> str:
        return jwt.encode(claims, key, algorithm="RS256", headers={"kid": kid})

    @app.get("/.well-known/openid-configuration")
    def discovery():
        return jsonify(
            {
                "issuer": issuer,
                "authorization_endpoint": f"{issuer}/authorize",
                "token_endpoint": f"{backchannel}/token",
                "jwks_uri": f"{backchannel}/jwks",
                "end_session_endpoint": f"{issuer}/logout",
                "response_types_supported": ["code"],
                "code_challenge_methods_supported": ["S256"],
                "id_token_signing_alg_values_supported": ["RS256"],
                "subject_types_supported": ["public"],
            }
        )

    @app.get("/jwks")
    def jwks():
        return jsonify({"keys": [jwk]})

    def _check_authorize(args) -> None:
        if args.get("client_id") != client_id or args.get("redirect_uri") not in redirect_uris:
            abort(400, "unknown client or redirect_uri")
        if args.get("response_type") != "code" or args.get("code_challenge_method") != "S256":
            abort(400, "only response_type=code with PKCE S256")
        if not args.get("code_challenge") or not args.get("state") or not args.get("nonce"):
            abort(400, "code_challenge, state and nonce are required")

    def _issue_code(args, username: str):
        if username not in USERS:
            abort(400, "unknown user")
        code = secrets.token_urlsafe(24)
        codes[code] = {
            "user": username,
            "redirect_uri": args["redirect_uri"],
            "challenge": args["code_challenge"],
            "nonce": args["nonce"],
            "exp": time.time() + 60,
        }
        return redirect(f"{args['redirect_uri']}?{urlencode({'code': code, 'state': args['state']})}")

    @app.get("/authorize")
    def authorize():
        _check_authorize(request.args)
        if request.args.get("login_hint"):
            return _issue_code(request.args, request.args["login_hint"])
        hidden = "".join(
            f'<input type="hidden" name="{html.escape(k)}" value="{html.escape(v)}">' for k, v in request.args.items()
        )
        buttons = "".join(
            f'<button name="user" value="{u}">{html.escape(d["name"])} <small>({", ".join(d["groups"]) or "employee"})</small></button>'
            for u, d in USERS.items()
        )
        page = f"""<!doctype html><meta charset="utf-8"><title>Mock sign-in</title>
<style>body{{font:16px system-ui;max-width:28rem;margin:4rem auto}}button{{display:block;width:100%;margin:.5rem 0;padding:.8rem;font:inherit;text-align:left}}</style>
<h1>Mock sign-in</h1><p>Local development only. Pick who you are:</p>
<form method="post" action="/authorize">{hidden}{buttons}</form>"""
        return page

    @app.post("/authorize")
    def authorize_post():
        _check_authorize(request.form)
        return _issue_code(request.form, request.form.get("user", ""))

    @app.post("/token")
    def token():
        form = request.form
        basic = request.authorization
        sent_client = form.get("client_id") or (basic.username if basic else None)
        if form.get("grant_type") != "authorization_code" or sent_client != client_id:
            return jsonify({"error": "invalid_request"}), 400
        entry = codes.pop(form.get("code", ""), None)
        if entry is None or entry["exp"] < time.time() or entry["redirect_uri"] != form.get("redirect_uri"):
            return jsonify({"error": "invalid_grant"}), 400
        verifier = form.get("code_verifier", "")
        if _b64url(hashlib.sha256(verifier.encode()).digest()) != entry["challenge"]:
            return jsonify({"error": "invalid_grant", "error_description": "PKCE verification failed"}), 400
        user = USERS[entry["user"]]
        now = int(time.time())
        base = {"iss": issuer, "sub": user["sub"], "iat": now, "exp": now + token_ttl}
        id_token = sign({**base, "aud": client_id, "nonce": entry["nonce"], "email": user["email"], "name": user["name"], "groups": user["groups"]})
        access_token = sign({**base, "aud": api_audience, "cid": client_id, "scp": ["openid", "profile", "email"], "groups": user["groups"], "email": user["email"], "name": user["name"]})
        return jsonify({"token_type": "Bearer", "expires_in": token_ttl, "id_token": id_token, "access_token": access_token})

    @app.get("/logout")
    def logout():
        return "Signed out of the mock IdP."

    return app


def main() -> None:  # pragma: no cover
    app = create_mock_idp(
        public_url=os.environ.get("MOCK_IDP_PUBLIC_URL", "http://localhost:9000"),
        internal_url=os.environ.get("MOCK_IDP_INTERNAL_URL"),
        client_id=os.environ.get("MOCK_IDP_CLIENT_ID", "expense-review-local"),
        redirect_uris=tuple(os.environ.get("MOCK_IDP_REDIRECT_URIS", "http://localhost:5173/auth/callback,http://localhost:8080/auth/callback").split(",")),
    )
    app.run(host=os.environ.get("MOCK_IDP_HOST", "127.0.0.1"), port=int(os.environ.get("MOCK_IDP_PORT", "9000")))


if __name__ == "__main__":  # pragma: no cover
    main()
