"""Submit a few demo claims to a local stack, signed in through the mock IdP.

    docker compose up            # in another terminal
    python -m claimreview.devtools.seed_demo

It runs the same Authorization Code + PKCE flow as the browser, picking the
user with login_hint, then posts claims with the session cookie and CSRF
token. Only for local development against the mock IdP.
"""

from __future__ import annotations

import os
import sys
from datetime import date, timedelta
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

import httpx

BASE = os.environ.get("APP_URL", "http://localhost:8080")


def signed_in_client(username: str) -> tuple[httpx.Client, str]:
    client = httpx.Client(base_url=BASE, timeout=60)
    login = client.get("/auth/login")
    authorize = urlparse(login.headers["location"])
    query = {k: v[0] for k, v in parse_qs(authorize.query).items()} | {"login_hint": username}
    idp = httpx.get(urlunparse(authorize._replace(query=urlencode(query))))
    back = urlparse(idp.headers["location"])
    client.get(f"{back.path}?{back.query}")
    me = client.get("/auth/me")
    me.raise_for_status()
    return client, me.json()["csrf_token"]


def claims() -> list[dict]:
    d = lambda n: (date.today() - timedelta(days=n)).isoformat()  # noqa: E731
    return [
        {"category": "meals", "amount": 9000, "expense_date": d(6), "merchant": "Garden Bistro",
         "description": "Dinner with my wife for our anniversary", "attendees": 2, "receipt_id": "GB-20931"},
        {"category": "travel_air", "amount": 6200, "expense_date": d(9), "merchant": "Rail Link Express",
         "description": "Train ticket Lahore to Islamabad for the Margalla Health meeting, no flights that morning", "receipt_id": "RL-88412"},
        {"category": "lodging", "amount": 46000, "expense_date": d(12), "merchant": "Harbour Inn Karachi",
         "description": "Hotel in Karachi for the Sutlej Logistics rollout", "nights": 2, "receipt_id": "HIK-5521"},
        {"category": "office_supplies", "amount": 3800, "expense_date": d(3), "merchant": "Stationers Hub",
         "description": "Misc items for the office"},
        {"category": "software", "amount": 120, "currency": "USD", "expense_date": d(20), "merchant": "CloudDiagram Pro",
         "description": "Annual licence for the diagram tool the architecture team uses", "receipt_id": "CDP-2026-114"},
    ]


def main() -> int:
    client, csrf = signed_in_client(os.environ.get("SEED_USER", "ayesha"))
    for body in claims():
        resp = client.post("/api/claims", json=body, headers={"X-CSRF-Token": csrf})
        print(resp.status_code, body["merchant"], resp.json().get("id", resp.json()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
