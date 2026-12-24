"""Tests of the demo server (demo/server.py) on the test database: the operator page with the
demo panel, and the /demo endpoints. The in-process worker is not started (no lifespan); planning
is done with the worker's own step, on the stub policy."""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import worker
from app.db.models import Container, Order, OrderStatus
from app.main import app as product_app
from depot.config import DepotConfig
from helpers import StubPolicy, TINY

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "demo"))
import server  # noqa: E402
import sim  # noqa: E402


@pytest.fixture
def demo(committed, r):
    """Demo server on the TINY test yard; its system is set by hand instead of the lifespan."""
    server.demo.system = sim.System(StubPolicy(), "test-model", r)
    server.demo.day = 0
    yield TestClient(server.app)         # not used as a context manager: no worker thread
    server.demo.system = None


def count(SessionLocal, model, *where):
    with SessionLocal() as s:
        return s.query(model).filter(*where).count()


def test_page_has_panel_and_product_page_has_not(demo):
    page = demo.get("/").text
    assert "/demo/static/demo.js" in page and "<aside>" in page
    assert demo.get("/demo/static/demo.js").status_code == 200
    assert demo.get("/app.js").status_code == 200
    assert "demo" not in TestClient(product_app).get("/").text


def test_browser_rechecks_ui_files(demo):
    for client, path in ((demo, "/demo/static/demo.js"), (demo, "/app.js"),
                         (TestClient(product_app), "/"), (TestClient(product_app), "/app.js")):
        first = client.get(path)
        assert first.headers["cache-control"] == "no-cache"
        again = client.get(path, headers={"If-None-Match": first.headers["etag"]})
        assert again.status_code == 304 and again.headers["cache-control"] == "no-cache"


def test_new_yard_ages_follow_the_model():
    r12 = DepotConfig(warmstart_age_mean=5, warmstart_age_mean_max=20, warmstart_age_max=60)
    assert sim.default_ages(r12) == (12, 60)
    fixed = DepotConfig(warmstart_age_mean=30, warmstart_age_max=90)      # no range of means
    assert sim.default_ages(fixed) == (30, 90)


def test_build_fills_the_yard(demo, committed):
    n = demo.post("/demo/build", json={"fill": 0.5, "seed": 1}).json()["containers"]
    assert n == TINY.n_blocks * TINY.n_bays * TINY.n_rows * TINY.n_tiers // 2
    state = demo.get("/demo/state").json()
    assert state["containers"] == n and state["day"] == 0 and state["retrieved"] == 0


def test_skip_ages_the_yard(demo):
    demo.post("/demo/build", json={"fill": 0.5, "mode": "uniform", "age_max": 10, "seed": 2})
    before = demo.get("/demo/state").json()["mean_age"]
    assert demo.post("/demo/skip", json={"days": 7}).json()["day"] == 7
    assert demo.get("/demo/state").json()["mean_age"] == pytest.approx(before + 7)


def test_gate_orders_go_through_the_product_api(demo, committed, r):
    demo.post("/demo/build", json={"fill": 0.25, "seed": 3})
    no = demo.get("/demo/container-no").json()["container_no"]
    assert demo.post("/orders/inbound", json={"container_no": no}).status_code == 201
    assert demo.post("/orders/outbound", json={}).status_code == 201
    assert count(committed, Order, Order.status == OrderStatus.QUEUED) == 2
    assert demo.post("/demo/clear-queue").json() == {"rejected": 2}


def test_autoplay_confirms_moves_then_starts_a_new_day(demo, committed, r):
    demo.post("/demo/build", json={"fill": 0.25, "seed": 4})
    n0 = count(committed, Container)
    no = demo.get("/demo/container-no").json()["container_no"]
    demo.post("/orders/inbound", json={"container_no": no})

    traffic = {"max_in": 2, "max_out": 0, "auto_days": True}
    assert demo.post("/demo/step", json={"n": 5, **traffic}).json()["actions"] == ["waiting"]
    assert worker.step(r, server.demo.system.policy, "test-model")      # the worker plans it
    assert demo.post("/demo/step", json={"n": 1, **traffic}).json()["actions"] == ["move"]
    assert count(committed, Order, Order.status == OrderStatus.DONE, Order.container_no == no) == 1

    res = demo.post("/demo/step", json={"n": 5, **traffic}).json()
    assert res["actions"] == ["day"] and res["day"] == 1
    assert count(committed, Container) >= n0 + 1
