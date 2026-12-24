"""Depot demo server: the deployed system plus a "control tower" panel that plays the gate.

    cd deploy && docker compose up -d          # postgres + redis
    python demo/server.py [--port 8077] [--reload]

Serves the product API and operator UI exactly as `app.main` does, adds the demo endpoints under
/demo, and runs the single order worker in-process, so do NOT also start `python -m app.worker`
or the compose `app` profile. The panel (demo/web) is injected into the operator page on the fly;
the product files are not changed.
"""
import argparse
import logging
import random
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

DEMO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO_DIR.parent / "deploy" / "api"))
sys.path.insert(0, str(DEMO_DIR))

import sim  # noqa: E402
from app import order_queue, worker  # noqa: E402
from app.db.operations import OperationError  # noqa: E402
from app.db.session import SessionLocal  # noqa: E402
from app.main import health, operation_error  # noqa: E402
from app.routers import moves, orders, yard  # noqa: E402
from app.settings import DEPLOY_DIR  # noqa: E402

log = logging.getLogger("depot.demo")

PANEL = ('<link rel="stylesheet" href="/demo/static/demo.css">\n'
         '  <script type="module" src="/demo/static/demo.js"></script>\n')


class Demo:
    """Demo session state: the loaded system, the simulated day and its random traffic."""
    system: sim.System | None = None
    day = 0
    rng = random.Random(0)
    lock = threading.Lock()          # one demo action at a time (autoplay ticks may overlap)


demo = Demo()


def run_worker(system: sim.System, stop: threading.Event) -> None:
    """The order worker loop of `app.worker`, on the demo's own model and Redis client."""
    with SessionLocal.begin() as s:
        order_queue.reconcile(system.redis, s)
    while not stop.is_set():
        try:
            if not worker.step(system.redis, system.policy, system.decided_by):
                stop.wait(worker.POLL_SECONDS)
        except Exception:
            log.exception("worker step failed")
            stop.wait(worker.POLL_SECONDS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    demo.system = sim.System.connect()
    stop = threading.Event()
    thread = threading.Thread(target=run_worker, args=(demo.system, stop), daemon=True,
                              name="order-worker")
    thread.start()
    log.info("demo started with model %s; worker running in-process", demo.system.decided_by)
    yield
    stop.set()
    thread.join(timeout=5)


app = FastAPI(title="Container depot (demo)", lifespan=lifespan)
app.include_router(orders.router)
app.include_router(moves.router)
app.include_router(yard.router)
app.add_exception_handler(OperationError, operation_error)
app.get("/health")(health)


def system() -> sim.System:
    if demo.system is None:
        raise HTTPException(503, "demo system not loaded")
    return demo.system


# ─── Demo endpoints ──────────────────────────────────────────────────────────

class BuildIn(BaseModel):
    fill: float = Field(0.5, ge=0, le=0.95)
    mode: str = Field("structured", pattern="^(structured|uniform)$")
    # Left out = the deployed model's training ages (sim.default_ages).
    age_mean: float | None = Field(None, ge=1, le=365)
    age_max: int | None = Field(None, ge=1, le=730)
    seed: int = Field(0, ge=0)


class TrafficIn(BaseModel):
    max_in: int = Field(ge=0, le=100)
    max_out: int = Field(ge=0, le=100)


class SkipIn(BaseModel):
    days: float = Field(gt=0, le=365)


class StepIn(TrafficIn):
    n: int = Field(1, ge=1, le=50)
    auto_days: bool = True


@app.get("/demo/state")
def state():
    """Simulated day, yard and move statistics, the model, and the panel's defaults (daily
    traffic, ages of a new yard)."""
    sys_ = system()
    cfg = sys_.policy.depot_config
    age_mean, age_max = sim.default_ages(cfg)
    return dict(day=demo.day, model=sys_.decided_by,
                yard=[cfg.n_blocks, cfg.n_bays, cfg.n_rows, cfg.n_tiers],
                max_in=cfg.max_in, max_out=cfg.max_out,
                age_mean=age_mean, age_max=age_max, **sim.stats(sys_))


@app.post("/demo/build")
def build(body: BuildIn):
    """Wipe everything and start over with a pre-filled yard."""
    with demo.lock:
        sys_ = system()
        mean, oldest = sim.default_ages(sys_.policy.depot_config)
        n = sim.build_yard(sys_, body.fill, body.mode, body.age_mean or mean,
                           body.age_max or oldest, body.seed)
        demo.day, demo.rng = 0, random.Random(body.seed)
    return dict(containers=n)


@app.get("/demo/container-no")
def new_container_no():
    """A valid container number that is not in the yard or on an open order (for a gate-in)."""
    with SessionLocal() as s:
        return dict(container_no=sim.fresh_no(s, demo.rng))


@app.post("/demo/day")
def day(body: TrafficIn):
    """One day of random gate traffic, queued now."""
    with demo.lock:
        n_in, n_out = sim.new_day(system(), body.max_in, body.max_out, demo.rng)
    return dict(inbound=n_in, outbound=n_out)


@app.post("/demo/skip")
def skip(body: SkipIn):
    """Let time pass: every stored timestamp moves `days` into the past."""
    with demo.lock:
        sim.skip_time(body.days)
        demo.day += body.days
    return dict(day=demo.day)


@app.post("/demo/clear-queue")
def clear_queue():
    """Reject every queued order."""
    with demo.lock:
        return dict(rejected=sim.reject_queued())


@app.post("/demo/step")
def step(body: StepIn):
    """Autoplay: up to `n` actions (confirm a crane move, or start a new day when all is done);
    stops early when it has to wait for the worker to plan."""
    done = []
    with demo.lock:
        for _ in range(body.n):
            what = sim.auto_step(system(), body.auto_days, body.max_in, body.max_out, demo.rng)
            if what == "day":
                demo.day += 1
            done.append(what)
            if what != "move":
                break
    return dict(actions=done, day=demo.day)


# ─── Operator UI with the demo panel ─────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
@app.get("/index.html", response_class=HTMLResponse)
def page():
    """The product operator page with the demo panel's stylesheet and script added."""
    html = (DEPLOY_DIR / "web" / "index.html").read_text(encoding="utf-8")
    return html.replace("</head>", PANEL + "</head>", 1)


app.mount("/demo/static", StaticFiles(directory=DEMO_DIR / "web"), name="demo")
app.mount("/", StaticFiles(directory=DEPLOY_DIR / "web", html=True), name="web")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8077)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    uvicorn.run("server:app", app_dir=str(DEMO_DIR), host=args.host, port=args.port,
                reload=args.reload, reload_dirs=[str(DEMO_DIR), str(DEPLOY_DIR / "api")])


if __name__ == "__main__":
    main()
