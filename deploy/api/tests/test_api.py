"""HTTP tests of the API: every endpoint through FastAPI's TestClient, with the database session,
Redis and the yard config swapped for the test ones (rolled-back depot_test session, Redis db 15,
the TINY layout). Worker planning is simulated with the same calls the worker makes."""
import pytest
from fastapi.testclient import TestClient

from app import order_queue
from app.adapter import YardConfig, decide, decide_with_reasons
from app.db.operations import plan_moves, start_order
from app.deps import get_redis, get_session, get_yard_config
from app.main import app
from helpers import StubPolicy, pass_days

A, B, C = "AAAU0000007", "BBBU0000000", "CCCU0000006"
INBOUND_0 = 0                                    # inbound action: stack (0, 0, 0)
OUT_BOTTOM_0 = 2 * 2 * 2                         # outbound action: slot (0, 0, 0, 0) in TINY


@pytest.fixture
def client(yard, r):
    app.dependency_overrides[get_session] = lambda: yard
    app.dependency_overrides[get_redis] = lambda: r
    app.dependency_overrides[get_yard_config] = lambda: YardConfig(StubPolicy.depot_config,
                                                                   StubPolicy.reward_config)
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


def plan(session, order_id, action=None):
    """What the worker does for one order: start it and store the policy's moves."""
    order = start_order(session, order_id, "test-model")
    plan_moves(session, order_id, decide(session, StubPolicy(action), order))


def gate_in(client, session, cno, action=INBOUND_0):
    """A complete inbound order: create, plan, confirm its store move."""
    order_id = client.post("/orders/inbound", json={"container_no": cno}).json()["order_id"]
    plan(session, order_id, action)
    move = client.get(f"/orders/{order_id}").json()["moves"][0]
    assert client.post(f"/moves/{move['move_id']}/confirm").status_code == 200
    return order_id


@pytest.fixture
def stacked(client, yard):
    """A (bottom), B, C (top) on stack (0, 0, 0)."""
    for cno in (A, B, C):
        gate_in(client, yard, cno)
    return client


# ─── Basics ──────────────────────────────────────────────────────────────────

def test_health_and_ui(client):
    assert client.get("/health").json() == {"status": "ok"}
    page = client.get("/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    assert client.get("/app.js").status_code == 200


def test_unknown_order_is_404(client):
    assert client.get("/orders/999").status_code == 404
    assert client.post("/orders/999/override", json={"reason": "x", "container_no": A}).status_code == 404


# ─── Creating orders ─────────────────────────────────────────────────────────

def test_create_inbound_queues_the_order(client, r):
    res = client.post("/orders/inbound", json={"container_no": A, "truck_no": "T1", "owner_line": "MSK"})
    assert res.status_code == 201
    body = res.json()
    assert body["type"] == "inbound" and body["status"] == "queued" and body["container_no"] == A
    assert r.lrange(order_queue.INBOUND, 0, -1) == [str(body["order_id"])]


def test_create_outbound_queues_the_order(client, r):
    res = client.post("/orders/outbound", json={"truck_no": "T2"})
    assert res.status_code == 201 and res.json()["container_no"] is None
    assert r.llen(order_queue.OUTBOUND) == 1


def test_inbound_validation(client):
    assert client.post("/orders/inbound", json={"container_no": "AAAU0000001"}).status_code == 409
    assert client.post("/orders/inbound", json={}).status_code == 422
    client.post("/orders/inbound", json={"container_no": A})
    dup = client.post("/orders/inbound", json={"container_no": A})
    assert dup.status_code == 409 and "open inbound order" in dup.json()["detail"]


# ─── Reading orders ──────────────────────────────────────────────────────────

def test_list_orders_newest_first_with_filter(client, yard):
    gate_in(client, yard, A)
    client.post("/orders/outbound", json={})
    orders = client.get("/orders").json()
    assert [o["type"] for o in orders] == ["outbound", "inbound"]
    assert [o["status"] for o in client.get("/orders", params={"status": "done"}).json()] == ["done"]
    assert len(client.get("/orders", params={"limit": 1}).json()) == 1
    assert client.get("/orders", params={"status": "nonsense"}).status_code == 422


def test_current_order_with_moves_and_model_proposal(stacked, yard):
    assert stacked.get("/orders/current").json() is None
    order_id = stacked.post("/orders/outbound", json={}).json()["order_id"]
    plan(yard, order_id, OUT_BOTTOM_0)
    cur = stacked.get("/orders/current").json()
    assert cur["order_id"] == order_id and cur["decided_by"] == "test-model"
    assert [m["move_type"] for m in cur["moves"]] == ["relocate", "relocate", "retrieve"]
    assert cur["moves"][-1]["from_pos"] == {"block": 0, "bay": 0, "row": 0, "tier": 0}
    assert cur["moves"][-1]["to_pos"] is None
    assert cur["model_container_no"] == A and cur["model_pos"]["tier"] == 0


# ─── Confirming moves ────────────────────────────────────────────────────────

def test_confirm_moves_in_order_completes_the_order(stacked, yard):
    order_id = stacked.post("/orders/outbound", json={}).json()["order_id"]
    plan(yard, order_id, OUT_BOTTOM_0)
    moves = stacked.get(f"/orders/{order_id}").json()["moves"]
    early = stacked.post(f"/moves/{moves[2]['move_id']}/confirm")
    assert early.status_code == 409 and "earlier moves" in early.json()["detail"]
    for m in moves:
        body = stacked.post(f"/moves/{m['move_id']}/confirm").json()
    assert body["status"] == "done" and body["completed_at"] is not None
    assert all(m["status"] == "done" for m in body["moves"])
    assert stacked.post(f"/moves/{moves[0]['move_id']}/confirm").status_code == 409
    assert stacked.post("/moves/999/confirm").status_code == 409


# ─── Reject / override / correction ──────────────────────────────────────────

def test_reject(stacked, yard):
    order_id = stacked.post("/orders/outbound", json={}).json()["order_id"]
    plan(yard, order_id)
    assert stacked.post(f"/orders/{order_id}/reject", json={"reason": ""}).status_code == 422
    body = stacked.post(f"/orders/{order_id}/reject", json={"reason": "truck left"}).json()
    assert body["status"] == "rejected" and body["reject_reason"] == "truck left"
    assert stacked.get("/orders/current").json() is None
    assert stacked.post(f"/orders/{order_id}/reject", json={"reason": "again"}).status_code == 409


def test_reject_refused_after_a_confirmed_move(stacked, yard):
    order_id = stacked.post("/orders/outbound", json={}).json()["order_id"]
    plan(yard, order_id, OUT_BOTTOM_0)
    first = stacked.get(f"/orders/{order_id}").json()["moves"][0]
    stacked.post(f"/moves/{first['move_id']}/confirm")
    res = stacked.post(f"/orders/{order_id}/reject", json={"reason": "x"})
    assert res.status_code == 409 and "confirmed" in res.json()["detail"]


def test_abort_after_a_confirmed_move(stacked, yard):
    order_id = stacked.post("/orders/outbound", json={}).json()["order_id"]
    plan(yard, order_id, OUT_BOTTOM_0)
    assert stacked.post(f"/orders/{order_id}/abort", json={"reason": "x"}).status_code == 409
    first = stacked.get(f"/orders/{order_id}").json()["moves"][0]
    stacked.post(f"/moves/{first['move_id']}/confirm")
    assert stacked.post(f"/orders/{order_id}/abort", json={"reason": ""}).status_code == 422
    body = stacked.post(f"/orders/{order_id}/abort", json={"reason": "crane fault"}).json()
    assert body["status"] == "aborted" and body["reject_reason"] == "crane fault"
    assert stacked.get("/orders/current").json() is None
    detail = stacked.get(f"/orders/{order_id}").json()
    assert [m["status"] for m in detail["moves"]] == ["done"]


def test_order_detail_shows_the_explanation(stacked, yard):
    order_id = stacked.post("/orders/outbound", json={}).json()["order_id"]
    order = start_order(yard, order_id, "test-model")
    moves, why = decide_with_reasons(yard, StubPolicy(OUT_BOTTOM_0 + 2), order)
    plan_moves(yard, order_id, moves, explanation=why)
    body = stacked.get(f"/orders/{order_id}").json()
    assert body["explanation"]["candidates"][0]["chosen"] is True
    assert body["explanation"]["candidates"][0]["pos"] == [0, 0, 0, 2]
    gate = stacked.get("/orders/current").json()
    assert gate["explanation"] == body["explanation"]


def test_override_outbound(stacked, yard):
    order_id = stacked.post("/orders/outbound", json={}).json()["order_id"]
    plan(yard, order_id, OUT_BOTTOM_0 + 2)                 # model: C, the top container
    res = stacked.post(f"/orders/{order_id}/override",
                       json={"reason": "oldest first", "container_no": A.lower()})
    assert res.status_code == 200
    body = res.json()
    assert body["container_no"] == A and body["model_container_no"] == C
    assert body["override_reason"] == "oldest first" and body["overridden_at"] is not None
    assert [m["move_type"] for m in body["moves"]] == ["relocate", "relocate", "retrieve"]


def test_override_errors(stacked, yard):
    order_id = stacked.post("/orders/outbound", json={}).json()["order_id"]
    plan(yard, order_id)
    bad = lambda body: stacked.post(f"/orders/{order_id}/override", json=body)
    assert bad({"container_no": A}).status_code == 422                        # no reason
    assert bad({"reason": "x", "container_no": "ZZZU0000001"}).status_code == 409
    assert bad({"reason": "x", "stack": {"block": 1, "bay": 0, "row": 0}}).status_code == 409


def test_override_inbound_stack(client, yard):
    order_id = client.post("/orders/inbound", json={"container_no": A}).json()["order_id"]
    plan(yard, order_id, INBOUND_0)
    body = client.post(f"/orders/{order_id}/override",
                       json={"reason": "keep block 0 free", "stack": {"block": 1, "bay": 1, "row": 0}}).json()
    assert body["moves"][0]["to_pos"] == {"block": 1, "bay": 1, "row": 0, "tier": 0}
    assert body["model_pos"] == {"block": 0, "bay": 0, "row": 0, "tier": 0}


def test_correction(stacked, yard):
    res = stacked.post("/orders/correction", json={
        "container_no": C.lower(), "stack": {"block": 1, "bay": 0, "row": 0}, "note": "housekeeping"})
    assert res.status_code == 201
    body = res.json()
    assert body["type"] == "correction" and body["status"] == "done" and body["note"] == "housekeeping"
    assert body["moves"][0]["to_pos"] == {"block": 1, "bay": 0, "row": 0, "tier": 0}
    not_top = stacked.post("/orders/correction", json={
        "container_no": A, "stack": {"block": 1, "bay": 1, "row": 0}, "note": "x"})
    assert not_top.status_code == 409 and "not on top" in not_top.json()["detail"]
    assert stacked.post("/orders/correction", json={
        "container_no": B, "stack": {"block": 1, "bay": 1, "row": 0}}).status_code == 422


def test_correction_refused_while_crane_busy(stacked, yard):
    order_id = stacked.post("/orders/outbound", json={}).json()["order_id"]
    plan(yard, order_id)
    res = stacked.post("/orders/correction", json={
        "container_no": C, "stack": {"block": 1, "bay": 0, "row": 0}, "note": "x"})
    assert res.status_code == 409 and "crane is working" in res.json()["detail"]


# ─── Yard view ───────────────────────────────────────────────────────────────

def test_yard_view(stacked, yard):
    pass_days(yard, 3)
    stacked.post("/orders/outbound", json={})
    y = stacked.get("/yard").json()
    assert len(y["blocks"]) == 2 and y["tick_seconds"] == 86400
    assert {c["container_no"] for c in y["containers"]} == {A, B, C}
    assert all(c["dwell_ticks"] >= 3 for c in y["containers"])
    assert y["crane"]["tier"] == 0 and y["queued"] == 1 and y["in_progress"] is None
    assert y["max_age"] == StubPolicy.reward_config.max_age
