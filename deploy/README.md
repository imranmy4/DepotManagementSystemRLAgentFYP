# Deployment

Serves one **finished** model — no training code lives or is imported here. The model is the
bundle in `deploy/model/` (put there by `training/promote.py`; path overridable with
`DEPOT_DEPLOY_MODEL_DIR`). From the `depot` core package it uses:

- `depot.inference.Policy` — load the model (+ VecNormalize + config) and pick actions
- `depot.env.DepotEnv` — the yard model the policy observes; `plan_relocations` for reshuffles

```
deploy/
  model/               # the deployed model bundle (gitignored)
  api/
    alembic/           # schema migrations
    app/
      settings.py      # .env settings
      iso6346.py       # container number validation
      adapter.py       # DB -> env -> policy -> planned crane moves
      order_queue.py   # Redis lists of order ids (outbound first, FIFO per type)
      worker.py        # the single worker: plans one order at a time
      db/              # models, session, seed (yard layout), operations (order flow)
  web/                 # operator UI (no build step; Three.js vendored), served by the API at /
  Dockerfile           # one image (API default command, worker = python -m app.worker); CPU torch
  docker-compose.yml   # postgres, redis; profile `app`: migrate, api (:8077), worker
```
## Running the system (Docker)

Needs only Docker (with Compose). Everything else is inside the image.

**First time**, from `deploy/`:
```bash
cp .env.example .env                       # set POSTGRES_PASSWORD (any value, local database only)
docker compose --profile app up -d --build
```
Open **http://localhost:8077**: the operator UI. The API is on the same address; its interactive
docs are at http://localhost:8077/docs.

The model bundle must be in `deploy/model/` first. It is not in git: create it from a trained run
with `python training/promote.py [run_id]` (repo root), or copy a bundle there (`best_model.zip`,
`best_vec_normalize.pkl`, `config_used.ini`, `SOURCE`).

Start-up order: Postgres and Redis → `migrate` (creates/updates the tables and seeds the yard
layout from the model, then exits) → API and worker.

**Every day**
```bash
docker compose --profile app up -d         # start (add --build only if code changed)
docker compose --profile app ps            # what is running / healthy
docker compose logs -f worker              # watch orders being planned (Ctrl+C stops watching only)
docker compose --profile app stop          # stop everything; data is kept
```

**When something changes**

| Changed | Do |
|---|---|
| The deployed model (`training/promote.py`) | `docker compose --profile app restart api worker` (the model folder is mounted, no rebuild) |
| Code in `depot/`, `deploy/api/`, `deploy/web/` | `docker compose --profile app up -d --build` |
| Dependencies (`uv add …`) | `docker compose --profile app up -d --build` |

**Resetting**
```bash
docker compose --profile app down          # remove the containers; the database is kept (volume)
docker compose --profile app down -v       # also DELETE the database: empty yard, fresh start
```

**Rules**
- Exactly one worker may run (it stands for the single crane). Never run the `app` profile next to
  a hand-started worker or the demo server (`demo/server.py`), which runs its own.
- The containers and a local development setup use the same Postgres database.

## Development (without the app containers)

```bash
docker compose up -d                       # only Postgres + Redis
cd api
python -m alembic upgrade head             # migrations
python -m app.db.seed                      # yard layout from deploy/model
python -m app.worker                       # the single worker (separate terminal)
uvicorn app.main:app --reload --port 8077            # API + UI at http://localhost:8077
```
Tests: `.venv/bin/python -m pytest` from the repo root (DB tests use a separate `depot_test`
database and Redis db 15, and skip if those are down).
