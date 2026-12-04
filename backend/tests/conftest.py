import base64
from urllib.parse import parse_qs, urlparse

import pytest

from claimreview.app import create_app
from claimreview.config import OIDCSettings, Settings
from claimreview.devtools.mock_idp import create_mock_idp
from claimreview.store.memory import MemoryRepository

ISSUER = "http://idp.test"
CLIENT_ID = "expense-review-local"
REDIRECT = "http://localhost:5173/auth/callback"
API_AUD = "api://expense-review"


class FlaskTransport:
    """Sends the OIDC client's HTTP calls to the mock IdP's test client. No sockets."""

    def __init__(self, idp_app):
        self.client = idp_app.test_client()

    def get_json(self, url):
        resp = self.client.get(urlparse(url).path)
        assert resp.status_code == 200, resp.data
        return resp.get_json()

    def post_form(self, url, data, auth=None):
        headers = {}
        if auth:
            headers["Authorization"] = "Basic " + base64.b64encode(f"{auth[0]}:{auth[1]}".encode()).decode()
        resp = self.client.post(urlparse(url).path, data=data, headers=headers)
        if resp.status_code >= 400:
            from claimreview.auth.oidc import AuthError

            raise AuthError(resp.get_data(as_text=True))
        return resp.get_json()


@pytest.fixture
def idp():
    return create_mock_idp(public_url=ISSUER, client_id=CLIENT_ID, redirect_uris=(REDIRECT,), api_audience=API_AUD)


@pytest.fixture
def settings():
    return Settings(
        secret_key="test-secret-" + "x" * 30,
        session_cookie_secure=False,
        oidc=OIDCSettings(issuer=ISSUER, client_id=CLIENT_ID, redirect_uri=REDIRECT, audience=API_AUD),
    )


@pytest.fixture
def make_app(idp, settings):
    def factory(provider=None, repo=None):
        return create_app(settings, repo=repo or MemoryRepository(), provider=provider, oidc_http=FlaskTransport(idp))

    return factory


def login(app_client, idp, username):
    """Run the real Authorization Code + PKCE flow against the mock IdP. Returns the CSRF token."""
    resp = app_client.get("/auth/login")
    assert resp.status_code == 302
    authorize = urlparse(resp.headers["Location"])
    params = {k: v[0] for k, v in parse_qs(authorize.query).items()}
    params["login_hint"] = username
    idp_resp = idp.test_client().get(authorize.path, query_string=params)
    assert idp_resp.status_code == 302, idp_resp.data
    back = urlparse(idp_resp.headers["Location"])
    cb = app_client.get(back.path, query_string=back.query)
    assert cb.status_code == 302, cb.data
    me = app_client.get("/auth/me")
    assert me.status_code == 200
    return me.get_json()["csrf_token"]
