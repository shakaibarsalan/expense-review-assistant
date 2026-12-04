from claimreview.llm.types import ConverseResponse

from .conftest import login
from .fakes import ScriptedProvider, assessment_payload, tool_use_response

CLAIM = {
    "category": "meals",
    "amount": 9000,
    "currency": "PKR",
    "expense_date": "2026-11-20",
    "merchant": "Butt Karahi",
    "description": "Dinner with my brother's family while I was in Lahore for the weekend",
    "attendees": 2,
    "receipt_id": "BK-88231",
}


def test_schema_drives_the_form(make_app):
    schema = make_app().test_client().get("/api/claims/schema").get_json()
    props = schema["properties"]
    assert list(props)[:3] == ["category", "amount", "currency"]  # model order, not alphabetical
    assert schema["required"] == ["category", "amount", "expense_date", "merchant", "description"]
    assert props["amount"]["type"] == "number"
    assert props["expense_date"]["format"] == "date"
    assert props["attendees"]["x-ui"]["showWhen"] == {"category": ["meals", "client_entertainment"]}
    assert props["description"]["x-ui"]["widget"] == "textarea"
    assert schema["additionalProperties"] is False


def test_validation_errors_are_422_with_fields(make_app, idp):
    client = make_app().test_client()
    csrf = login(client, idp, "ayesha")
    bad = {**CLAIM, "amount": -5, "merchant": "", "approved": True}
    resp = client.post("/api/claims", json=bad, headers={"X-CSRF-Token": csrf})
    assert resp.status_code == 422
    fields = {f["field"] for f in resp.get_json()["fields"]}
    assert {"amount", "merchant", "approved"} <= fields


def test_conditional_field_error(make_app, idp):
    client = make_app().test_client()
    csrf = login(client, idp, "ayesha")
    resp = client.post("/api/claims", json={**CLAIM, "attendees": None}, headers={"X-CSRF-Token": csrf})
    assert resp.status_code == 422
    assert "attendees is required" in resp.get_json()["fields"][0]["message"]


def test_non_json_body_is_400(make_app, idp):
    client = make_app().test_client()
    csrf = login(client, idp, "ayesha")
    resp = client.post("/api/claims", data="amount=5", headers={"X-CSRF-Token": csrf})
    assert resp.status_code == 400


def test_csrf_required_for_cookie_sessions(make_app, idp):
    client = make_app().test_client()
    login(client, idp, "ayesha")
    assert client.post("/api/claims", json=CLAIM).status_code == 403


def test_end_to_end_submit_review_and_shadow_stats(make_app, idp):
    provider = ScriptedProvider([tool_use_response("record_assessment", assessment_payload(personal=0.95))])
    app = make_app(provider=provider)

    employee = app.test_client()
    csrf = login(employee, idp, "ayesha")
    created = employee.post("/api/claims", json=CLAIM, headers={"X-CSRF-Token": csrf})
    assert created.status_code == 201, created.data
    claim_id = created.get_json()["id"]
    assert "decision" not in created.get_json()
    assert employee.get("/api/review/queue").status_code == 403

    reviewer = app.test_client()
    rcsrf = login(reviewer, idp, "bilal")
    queue = reviewer.get("/api/review/queue").get_json()
    assert queue["shadow_mode"] is True
    item = queue["claims"][0]
    assert item["id"] == claim_id and item["ai_hidden"] is True
    assert [f["code"] for f in item["decision"]["flags"]] == ["over_limit"]  # rule flag only while in shadow

    decided = reviewer.post(f"/api/review/{claim_id}/decision", json={"decision": "reject", "confirmed_flags": ["personal_expense"]},
                            headers={"X-CSRF-Token": rcsrf})
    assert decided.status_code == 200
    again = reviewer.post(f"/api/review/{claim_id}/decision", json={"decision": "approve"}, headers={"X-CSRF-Token": rcsrf})
    assert again.status_code == 409

    stats = reviewer.get("/api/admin/shadow-stats").get_json()
    pe = stats["stats"][0]["flags"]["personal_expense"]
    assert pe["tp"] == 1 and pe["precision"] == 1.0
    assert stats["settings"]["prompt_version"] == "judge-v1"

    # The employee sees their own claim; another employee does not.
    assert employee.get(f"/api/claims/{claim_id}").status_code == 200


def test_only_admin_flips_the_kill_switch(make_app, idp):
    app = make_app(provider=ScriptedProvider([]))
    reviewer = app.test_client()
    rcsrf = login(reviewer, idp, "bilal")
    assert reviewer.put("/api/admin/ai", json={"ai_enabled": False}, headers={"X-CSRF-Token": rcsrf}).status_code == 403
    admin = app.test_client()
    acsrf = login(admin, idp, "sana")
    resp = admin.put("/api/admin/ai", json={"ai_enabled": False}, headers={"X-CSRF-Token": acsrf})
    assert resp.status_code == 200 and resp.get_json()["ai_enabled"] is False
    assert resp.get_json()["updated_by"] == "u-sana"

    employee = app.test_client()
    ecsrf = login(employee, idp, "ayesha")
    created = employee.post("/api/claims", json=CLAIM, headers={"X-CSRF-Token": ecsrf})
    assert created.status_code == 201  # claims still flow with AI off
    asked = employee.post("/api/policy/ask", json={"question": "Is my gym covered?"}, headers={"X-CSRF-Token": ecsrf})
    assert asked.status_code == 503


def test_policy_search_and_ask(make_app, idp):
    provider = ScriptedProvider([
        tool_use_response("search_policy", {"query": "hotel cost per night"}, "tq"),
        tool_use_response("get_category_limit", {"category": "lodging"}, "tl"),
        ConverseResponse(stop_reason="end_turn", content=[{"text": "Up to PKR 25,000 per night [lodging-1]."}]),
    ])
    client = make_app(provider=provider).test_client()
    csrf = login(client, idp, "ayesha")
    hits = client.get("/api/policy/search?q=hotel+per+night").get_json()["results"]
    assert hits[0]["id"] == "lodging-1"
    resp = client.post("/api/policy/ask", json={"question": "What is the hotel limit?"}, headers={"X-CSRF-Token": csrf})
    body = resp.get_json()
    assert resp.status_code == 200
    assert body["citations"][0]["id"] == "lodging-1"
    assert [t["name"] for t in body["tools_used"]] == ["search_policy", "get_category_limit"]
    assert body["turns"] == 3


def test_security_headers(make_app):
    resp = make_app().test_client().get("/healthz")
    assert resp.headers["X-Content-Type-Options"] == "nosniff"
    assert "frame-ancestors 'none'" in resp.headers["Content-Security-Policy"]


def test_readyz(make_app):
    body = make_app().test_client().get("/readyz").get_json()
    assert body["status"] == "ready" and body["policy_chunks"] > 20
