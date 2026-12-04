"""Settings read once at startup from the environment (and Secrets Manager for secrets)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from .secrets import get_secret

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("DATA_DIR", REPO_ROOT / "data"))


def _bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class OIDCSettings:
    issuer: str = ""
    client_id: str = ""
    client_secret: str | None = None
    redirect_uri: str = ""
    audience: str = ""  # expected `aud` of access tokens (API clients); defaults to client_id
    discovery_url: str = ""  # optional override, e.g. a Docker-internal hostname
    scopes: str = "openid profile email groups"
    groups_claim: str = "groups"
    reviewer_group: str = "expense-reviewers"
    admin_group: str = "expense-admins"
    post_login_redirect: str = "/"

    @property
    def enabled(self) -> bool:
        return bool(self.issuer and self.client_id)


@dataclass(frozen=True)
class Settings:
    app_env: str = "development"
    secret_key: str = ""
    storage: str = "memory"  # memory | dynamodb
    dynamodb_table: str = "expense-review"
    dynamodb_endpoint: str | None = None
    aws_region: str = "us-east-1"
    llm_provider: str = "none"  # bedrock | openai_compat | recorded | none
    bedrock_model_id: str = "global.anthropic.claude-opus-5-5"
    openai_base_url: str = "https://api.groq.com/openai/v1"
    openai_model: str = "openai/gpt-oss-120b"
    openai_api_key: str | None = None
    openai_reasoning_effort: str | None = "low"
    cassette_path: str = ""
    embedder: str = "lsa"  # lsa | bge-small | titan
    ai_enabled_default: bool = True
    shadow_mode_default: bool = True
    policy_path: Path = field(default_factory=lambda: DATA_DIR / "policy" / "handbook.md")
    oidc: OIDCSettings = field(default_factory=OIDCSettings)
    session_cookie_secure: bool = True

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    @classmethod
    def from_env(cls) -> Settings:
        app_env = os.environ.get("APP_ENV", "development")
        oidc = OIDCSettings(
            issuer=os.environ.get("OIDC_ISSUER", "").rstrip("/"),
            client_id=os.environ.get("OIDC_CLIENT_ID", ""),
            client_secret=get_secret("OIDC_CLIENT_SECRET"),
            redirect_uri=os.environ.get("OIDC_REDIRECT_URI", ""),
            audience=os.environ.get("OIDC_AUDIENCE", "") or os.environ.get("OIDC_CLIENT_ID", ""),
            discovery_url=os.environ.get("OIDC_DISCOVERY_URL", ""),
            scopes=os.environ.get("OIDC_SCOPES", "openid profile email groups"),
            groups_claim=os.environ.get("OIDC_GROUPS_CLAIM", "groups"),
            reviewer_group=os.environ.get("OIDC_REVIEWER_GROUP", "expense-reviewers"),
            admin_group=os.environ.get("OIDC_ADMIN_GROUP", "expense-admins"),
            post_login_redirect=os.environ.get("POST_LOGIN_REDIRECT", "/"),
        )
        settings = cls(
            app_env=app_env,
            secret_key=get_secret("FLASK_SECRET_KEY") or "",
            storage=os.environ.get("STORAGE", "memory"),
            dynamodb_table=os.environ.get("DYNAMODB_TABLE", "expense-review"),
            dynamodb_endpoint=os.environ.get("DYNAMODB_ENDPOINT") or None,
            aws_region=os.environ.get("AWS_REGION", "us-east-1"),
            llm_provider=os.environ.get("LLM_PROVIDER", "none"),
            bedrock_model_id=os.environ.get("BEDROCK_MODEL_ID", "global.anthropic.claude-opus-5-5"),
            openai_base_url=os.environ.get("OPENAI_BASE_URL", "https://api.groq.com/openai/v1"),
            openai_model=os.environ.get("OPENAI_MODEL", "openai/gpt-oss-120b"),
            openai_api_key=get_secret("OPENAI_API_KEY"),
            openai_reasoning_effort=os.environ.get("OPENAI_REASONING_EFFORT", "low") or None,
            cassette_path=os.environ.get("CASSETTE_PATH", ""),
            embedder=os.environ.get("EMBEDDER", "lsa"),
            ai_enabled_default=_bool("AI_ENABLED", True),
            shadow_mode_default=_bool("SHADOW_MODE", True),
            oidc=oidc,
            session_cookie_secure=_bool("SESSION_COOKIE_SECURE", app_env == "production"),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        if self.is_production:
            if len(self.secret_key) < 32:
                raise RuntimeError("FLASK_SECRET_KEY must be set (32+ chars) in production")
            if not self.oidc.enabled:
                raise RuntimeError("OIDC_ISSUER and OIDC_CLIENT_ID must be set in production")
            if self.oidc.issuer.startswith("http://"):
                raise RuntimeError("OIDC issuer must be https in production")
