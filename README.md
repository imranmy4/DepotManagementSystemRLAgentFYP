# Container Depot RL Agent

A reinforcement-learning agent that runs an **empty-container depot**, and a deployable depot
management system built around it. Final-year undergraduate project.

The agent decides, for every truck at the gate:
- **gate-in:** which stack a newly arrived container is placed on;
- **gate-out:** which container is released. Empty containers of the same size and line are
  interchangeable, so an outbound order asks for *a* container and the agent chooses which.

The system around it keeps the yard in PostgreSQL, queues orders, turns each decision into
step-by-step crane instructions for the operator, and shows the yard in a 3D web view.

---

## Research objective

A depot operator constantly trades off three costs that pull in different directions:

| Cost | Wants | Conflicts with |
|---|---|---|
| **Idle time** | release the oldest containers first | they are often buried or far away |
| **Crane travel** | release containers near the crane | ignores age and burial |
| **Reshuffles** (moving containers that block the target) | release accessible containers | lets old containers stay buried |

Fixed rules of thumb (oldest first, nearest first) optimise one cost at the expense of the
others, and placement decisions made today decide how expensive tomorrow's releases are.
**Objective:** learn a policy that balances all three across both placement and release, with
no advance knowledge of future arrivals or departures, and compare it against strong heuristics.

## Methodology

**Environment** (`depot/env.py`, a Gymnasium environment)
- Yard of 6 blocks on a 2×3 grid; each block 4 bays × 4 rows × 6 tiers (96 stacks, 576 slots).
  One crane serves the whole yard; crane travel is the Manhattan distance on the block grid.
- One tick = one day. Each day brings a random number of inbound and outbound orders (none
  announced in advance), so the problem is partially observable.
- Containers are anonymous to the model: it sees only where they are and how long they have been
  in the yard (dwell). Real container numbers live in the database, not in the model.
- Episodes start from a yard already in operation: 0–95 % full, with long-tailed ages (most boxes
  young, a few well past the release deadline) sorted oldest at the bottom of each stack.

**Observation:** occupancy and dwell for every slot, per-stack summaries (height, top and
oldest dwell, distance from the crane), per-block oldest dwell, and yard-level scalars.

**Actions:** one flat discrete action space, "place on stack *s*" or "retrieve the container in
slot *x*". An **action mask** allows only physically possible actions (no full stacks, and
enough free space elsewhere to move the containers above the target). Costs such as burial are
learned from the reward, not forbidden by the mask.

**Reshuffling:** the agent picks *what* to retrieve; the containers on top are moved by an
external rule. It extends the MinMax heuristic (Caserta et al., 2009): each container goes where it
buries nothing more urgent, preferring safe stack heights and nearby blocks.

**Reward** (`depot/reward.py`, weights in `configs/config.ini`): penalties for reshuffles
(scaled by how far the container is moved), crane travel, burying old containers, cliffs between
neighbouring stacks (stability), blocks that stray from a pyramid shape, the average age of the yard
each day, and containers past a release deadline; bonuses for releasing old containers, rising as the
deadline approaches.

**Learning:** MaskablePPO (sb3-contrib) with VecNormalize, and a custom per-slot scoring network
(`depot/policy.py`): the same small network scores every stack (placement) and every slot
(retrieval), so the policy scales with the yard and sees each candidate's own features.
Trained on GPU for 10M steps (about 2 hours), 3 random seeds.

**Evaluation** (`training/evaluate.py`): every policy plays the same seeded episodes (a paired
comparison) against five baselines: Random, FIFO (oldest out), Nearest (closest to the crane),
**Planner**, a strong hand-written heuristic that uses the reward's own weights, and **NoDig**, the
same heuristic without reshuffles. The main
benchmark is a **stress grid**: 22 scenarios (yard fill 0–95 % × a younger and an older yard).

## Results

Results will be added here for the final model. Until then, run the benchmark yourself:
`python training/evaluate.py --stress` (see [training/README.md](training/README.md)).

**Known limitations:**
- The cost priorities (how many days of age are worth one reshuffle or one block of crane travel) come
  from one industry collaborator; other depots may rank them differently. They are settings, but
  changing them needs a retrain.
- The yard layout is simplified: identical blocks, and every stack can be reached from above.
- Demand per slot is higher than in the depot we visited, chosen to reproduce its typical length of stay.
- The final model (3 seeds) has not been trained yet.

---

## Repository

```
depot/        core package shared by training and deployment: environment, reward, reshuffler,
              policy network, config handling, run folders, model loading (inference)
training/     train, evaluate (incl. baselines and the stress grid), significance test, promote a run → see training/README.md
deploy/       the deployable system: FastAPI API, worker, database (Alembic), web UI, Docker → see deploy/README.md
demo/         demo server: the deployed system plus a control-tower panel (gate traffic, yard builder, time skip, autoplay)
configs/      config.ini: every environment, reward, training and evaluation setting
tests/        tests of the core package (deploy/api/tests: tests of the system)
models/, logs/  trained runs and TensorBoard logs (not in git)
```
`training/` and `deploy/` only import from `depot/`, never from each other: the deployed
system never loads training code.

**System architecture**
```
web UI ──HTTP──▶ FastAPI ──▶ PostgreSQL (the yard and all orders: source of truth)
                    │
                    └──▶ Redis queue (order ids) ──▶ single worker ──▶ model ──▶ crane steps
```
Orders come from the depot's gate / control-tower system, which calls the API (gate-in: a
container arrived; gate-out: release one). One worker = one crane: orders are planned one at a
time on the real, current yard. The crane operator confirms each crane step in the UI; they can
also override the model's choice, reject an order, or record moves made outside the system.

---

## Getting started

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), Docker (for the database and the
deployed system). Training on GPU needs an NVIDIA card with CUDA; everything else runs on CPU.

```bash
git clone https://github.com/imranmy4/DepotManagementSystemRLAgentFYP.git
cd DepotManagementSystemRLAgentFYP
uv sync --all-extras          # creates .venv with the exact locked versions (+ test tools)
cp deploy/.env.example deploy/.env   # database settings, read by the system, its tests and the demo
```
Run commands with `.venv/bin/python …` (or activate the venv, or use `uv run …`). Every script
works from any directory.

### Train and evaluate (details: [training/README.md](training/README.md))
```bash
python training/train.py --smoke            # quick check that everything is wired up
python training/train.py                    # full run with configs/config.ini (GPU, ~2 h)
python training/train.py --seed 1           # any setting can be overridden on the command line
training/tensorboard.sh                     # learning curves of the latest run
python training/evaluate.py                 # agent vs baselines, 50 episodes
python training/evaluate.py --stress        # the benchmark: 22 scenarios
python training/significance.py             # paired significance test, agent vs baselines
```

### Test
```bash
.venv/bin/python -m pytest                  # all tests
.venv/bin/python -m pytest tests/test_reward.py::<test_name>   # one test
```
The system tests need Postgres and Redis (`cd deploy && docker compose up -d`); they use their
own `depot_test` database and Redis db 15, and are skipped if those are not running.

### Deploy (details: [deploy/README.md](deploy/README.md))
```bash
python training/promote.py [run_id]         # put a trained model into deploy/model/
cd deploy
docker compose --profile app up -d --build  # database, queue, API, worker
```
Then open **http://localhost:8077** for the operator UI. API documentation:
http://localhost:8077/docs.

### Demo
```bash
cd deploy && docker compose up -d           # database + queue only
python demo/server.py                       # http://localhost:8077, runs its own worker: don't start another one
```
The demo serves the same operator UI with a "control tower" panel that plays the gate: gate-in /
gate-out orders through the real API, a day of random traffic, time skip, autoplay and a yard
builder (which wipes the yard).

## Configuration

All settings live in `configs/config.ini` (`[depot]` yard and demand, `[reward]` weights,
`[train]` PPO and network, `[eval]` benchmark, `[significance]` test). Precedence: code defaults < `config.ini` <
command line (`--<setting> value`). Each training run saves the exact configuration it used next
to the model, and evaluation and deployment always load a model together with its own settings.
