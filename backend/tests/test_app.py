import pytest

from claimreview.app import create_app
from claimreview.config import OIDCSettings, Settings


def test_healthz():
    app = create_app(Settings())
    resp = app.test_client().get("/healthz")
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "ok"


def test_production_refuses_weak_secret():
    with pytest.raises(RuntimeError, match="FLASK_SECRET_KEY"):
        Settings(app_env="production", secret_key="short").validate()


def test_production_requires_https_issuer():
    s = Settings(
        app_env="production",
        secret_key="x" * 40,
        oidc=OIDCSettings(issuer="http://idp.example", client_id="abc"),
    )
    with pytest.raises(RuntimeError, match="https"):
        s.validate()


def test_unknown_route_is_json_404():
    app = create_app(Settings())
    resp = app.test_client().get("/nope")
    assert resp.status_code == 404
    assert resp.get_json()["error"] == "not_found"
