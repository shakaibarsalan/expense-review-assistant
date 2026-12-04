import time
from urllib.parse import parse_qs, urlparse

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from claimreview.auth.oidc import AuthError, OIDCClient, pkce_pair, roles_from_claims

from .conftest import API_AUD, CLIENT_ID, ISSUER, REDIRECT, FlaskTransport, login


def idp_token(idp, **overrides):
    mock = idp.config["mock"]
    now = int(time.time())
    claims = {"iss": ISSUER, "sub": "u-bilal", "aud": API_AUD, "iat": now, "exp": now + 600, "groups": ["expense-reviewers"], "name": "Bilal"}
    claims.update(overrides)
    return jwt.encode(claims, mock["key"], algorithm="RS256", headers={"kid": mock["kid"]})


def test_login_flow_sets_session_with_roles(make_app, idp):
    client = make_app().test_client()
    login(client, idp, "sana")
    user = client.get("/auth/me").get_json()["user"]
    assert user["sub"] == "u-sana"
    assert user["roles"] == ["admin", "employee", "reviewer"]


def test_authorize_url_uses_pkce_s256(make_app):
    resp = make_app().test_client().get("/auth/login")
    q = parse_qs(urlparse(resp.headers["Location"]).query)
    assert q["code_challenge_method"] == ["S256"]
    assert q["response_type"] == ["code"]
    assert len(q["code_challenge"][0]) == 43 and q["state"] and q["nonce"]
    assert q["redirect_uri"] == [REDIRECT]


def test_session_cookie_flags(make_app, idp):
    app = make_app()
    app.config["SESSION_COOKIE_SECURE"] = True
    resp = app.test_client().get("/auth/login")
    cookie = resp.headers["Set-Cookie"]
    assert "HttpOnly" in cookie and "SameSite=Lax" in cookie and "Secure" in cookie


def test_callback_rejects_wrong_state(make_app, idp):
    client = make_app().test_client()
    resp = client.get("/auth/login")
    params = {k: v[0] for k, v in parse_qs(urlparse(resp.headers["Location"]).query).items()}
    params["login_hint"] = "ayesha"
    back = urlparse(idp.test_client().get("/authorize", query_string=params).headers["Location"])
    code = parse_qs(back.query)["code"][0]
    bad = client.get("/auth/callback", query_string={"code": code, "state": "forged"})
    assert bad.status_code == 400
    assert bad.get_json()["error"] == "state_mismatch"


def test_callback_without_login_is_rejected(make_app):
    resp = make_app().test_client().get("/auth/callback?code=abc&state=xyz")
    assert resp.status_code == 400


def test_idp_rejects_wrong_pkce_verifier(idp):
    verifier, challenge = pkce_pair()
    params = {"client_id": CLIENT_ID, "redirect_uri": REDIRECT, "response_type": "code", "code_challenge": challenge,
              "code_challenge_method": "S256", "state": "s", "nonce": "n", "login_hint": "ayesha"}
    code = parse_qs(urlparse(idp.test_client().get("/authorize", query_string=params).headers["Location"]).query)["code"][0]
    resp = idp.test_client().post("/token", data={"grant_type": "authorization_code", "code": code, "client_id": CLIENT_ID,
                                                   "redirect_uri": REDIRECT, "code_verifier": verifier + "x"})
    assert resp.status_code == 400


@pytest.fixture
def oidc(idp, settings):
    return OIDCClient(settings.oidc, http=FlaskTransport(idp))


def test_verify_accepts_good_access_token(oidc, idp):
    claims = oidc.verify(idp_token(idp), audience=API_AUD)
    assert claims["sub"] == "u-bilal"


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"aud": "someone-else"}, "(?i)audience"),
        ({"iss": "https://evil.test"}, "issuer"),
        ({"exp": int(time.time()) - 3600}, "expired"),
    ],
)
def test_verify_rejects_bad_claims(oidc, idp, overrides, message):
    with pytest.raises(AuthError, match=message):
        oidc.verify(idp_token(idp, **overrides), audience=API_AUD)


def test_verify_rejects_unsigned_and_foreign_keys(oidc, idp):
    unsigned = jwt.encode({"iss": ISSUER, "sub": "x", "aud": API_AUD, "iat": 1, "exp": 9999999999}, key=None, algorithm="none")
    with pytest.raises(AuthError, match="not allowed"):
        oidc.verify(unsigned, audience=API_AUD)
    other_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    forged = jwt.encode({"iss": ISSUER, "sub": "x", "aud": API_AUD, "iat": int(time.time()), "exp": int(time.time()) + 60},
                        other_key, algorithm="RS256", headers={"kid": idp.config["mock"]["kid"]})
    with pytest.raises(AuthError, match="Signature"):
        oidc.verify(forged, audience=API_AUD)


def test_hs256_with_public_key_is_refused(oidc, idp):
    # The classic algorithm-confusion trick: sign HS256 with the public key as the secret.
    token = jwt.encode({"iss": ISSUER, "sub": "x", "aud": API_AUD}, "any-secret-at-least-32-bytes-long-xx", algorithm="HS256")
    with pytest.raises(AuthError, match="not allowed"):
        oidc.verify(token, audience=API_AUD)


def test_nonce_mismatch(oidc, idp):
    tok = idp_token(idp, aud=CLIENT_ID, nonce="expected")
    with pytest.raises(AuthError, match="nonce"):
        oidc.verify(tok, audience=CLIENT_ID, nonce="different")


def test_bearer_token_on_api(make_app, idp):
    client = make_app().test_client()
    ok = client.get("/api/review/queue", headers={"Authorization": f"Bearer {idp_token(idp)}"})
    assert ok.status_code == 200
    employee = client.get("/api/review/queue", headers={"Authorization": f"Bearer {idp_token(idp, groups=[])}"})
    assert employee.status_code == 403
    bad = client.get("/api/review/queue", headers={"Authorization": "Bearer not.a.jwt"})
    assert bad.status_code == 401


def test_unauthenticated_api_is_401(make_app):
    assert make_app().test_client().get("/api/claims/mine").status_code == 401


def test_roles_from_groups(settings):
    assert roles_from_claims({"groups": "expense-reviewers"}, settings.oidc) == {"employee", "reviewer"}
    assert roles_from_claims({}, settings.oidc) == {"employee"}


def test_logout_clears_session(make_app, idp):
    client = make_app().test_client()
    login(client, idp, "ayesha")
    assert client.post("/auth/logout").get_json()["end_session_endpoint"] == f"{ISSUER}/logout"
    assert client.get("/auth/me").status_code == 401
