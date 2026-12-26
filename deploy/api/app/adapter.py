"""DB ⇄ env adapter: rebuilds the live yard from Postgres as a DepotEnv, lets the policy decide
an order, and turns the decision into crane moves for operations.plan_moves.

    policy = load_policy(session)                  # deployed model + layout check
    moves, why = decide_with_reasons(session, policy, order)   # -> moves + explanation
    plan_moves(session, order.order_id, moves, explanation=why)

    yard = load_yard_config(session)               # layout + reward only, no network (API)
    moves = plan_override(session, yard, order, container_no=... | stack=...)
    override_order(session, order.order_id, moves, reason)
"""
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from sqlalchemy.orm import Session

from depot import paths
from depot.config import load_run_config
from depot.env import DepotConfig, DepotEnv
from depot.inference import Policy
from depot.reward import RewardConfig

from app.db.models import MoveType, Order, OrderType
from app.db.operations import (
    OperationError, PlannedMove, crane_position, current_yard, db_now, occupancy,
)
from app.db.seed import LayoutMismatch, layout_diff
from app.settings import settings

# Candidates kept in an order's explanation (the depot asked to see 3-5 options per move).
N_CANDIDATES = 3


class NoValidAction(RuntimeError):
    """The order cannot be served in the current yard (outbound from empty, inbound into full)."""


@dataclass(frozen=True)
class YardConfig:
    """The deployed model's yard and reward settings without the network: enough to rebuild the
    env and plan relocations for an operator's choice."""
    depot_config: DepotConfig
    reward_config: RewardConfig


def load_yard_config(session: Session) -> YardConfig:
    """Config of the deployed model, checked against the database layout."""
    depot_config, reward_config = load_run_config(paths.DEPLOY_MODEL_DIR)
    diff = layout_diff(session, depot_config)
    if diff:
        raise LayoutMismatch(f"database layout does not match the deployed model: {diff}")
    return YardConfig(depot_config, reward_config)


def load_policy(session: Session) -> Policy:
    """Load the deployed model and check that the database layout matches its yard."""
    policy = Policy.load(paths.DEPLOY_MODEL_DIR)
    diff = layout_diff(session, policy.depot_config)
    if diff:
        raise LayoutMismatch(f"database layout does not match the deployed model: {diff}")
    return policy


def dwell_ticks(arrived_at: datetime, now: datetime, tick_seconds: int) -> int:
    """Whole ticks since yard arrival (never negative)."""
    return max(0, int((now - arrived_at).total_seconds() // tick_seconds))


def build_env(session: Session, policy: Policy | YardConfig, order_type: OrderType) -> DepotEnv:
    """DepotEnv holding the current yard, crane and order mode, ready for policy.act."""
    now = db_now(session)
    cfg = policy.depot_config
    env = DepotEnv(cfg, reward_config=policy.reward_config)

    env.grid = np.full((cfg.n_blocks, cfg.n_bays, cfg.n_rows, cfg.n_tiers), -1, dtype=np.int32)
    for c in current_yard(session):
        env.grid[c.pos] = dwell_ticks(c.arrived_at, now, settings.tick_seconds)
    env.crane_pos = np.array(crane_position(session), dtype=np.int32)
    inbound = order_type == OrderType.INBOUND
    env.mode = 0 if inbound else 1
    env.n_in_remaining, env.n_out_remaining = (1, 0) if inbound else (0, 1)
    return env


def action_to_moves(env: DepotEnv, action: int) -> list[PlannedMove]:
    """Crane moves for an env action: one store, or relocations followed by one retrieve."""
    kind, *pos = env.decode_action(action)
    pos = tuple(int(x) for x in pos)
    if kind == "inbound":
        bl, ba, r = pos
        return [PlannedMove(MoveType.STORE, None, (bl, ba, r, int(env._stack_height(bl, ba, r))))]

    bl, ba, r, h = pos
    # Plain ints: the reshuffler returns numpy integers, which the DB driver cannot bind.
    moves = [PlannedMove(MoveType.RELOCATE, tuple(map(int, m[1:5])), tuple(map(int, m[5:9])))
             for m in env.plan_relocations(bl, ba, r, h)]
    travel = env.crane_dist(env.crane_pos, (bl, ba, r))
    moves.append(PlannedMove(MoveType.RETRIEVE, (bl, ba, r, h), None, crane_travel=travel))
    return moves


def trained_age_limit(depot_config: DepotConfig) -> int:
    """Oldest container age (ticks) the model saw in training: the oldest pre-filled age plus
    the longest episode."""
    return int(depot_config.warmstart_age_max + max(depot_config.n_ticks, depot_config.n_ticks_max))


def explain(env: DepotEnv, policy: Policy, action: int, k: int = N_CANDIDATES) -> dict:
    """Why the policy chose `action`: its top-k candidates with the probability it gave each and
    the facts it weighs (outbound: age, crane travel, containers on top; inbound: tier, age of
    the oldest container below), plus a note when containers are older than the model was
    trained on (their ages are outside what it learned from). JSON-ready."""
    heights = (env.grid >= 0).sum(axis=3)
    candidates = []
    for a, prob in policy.ranked(env, k):
        kind, *pos = env.decode_action(a)
        pos = [int(x) for x in pos]
        c = dict(chosen=a == action, probability=round(prob, 4))
        if kind == "outbound":
            bl, ba, r, h = pos
            c.update(pos=pos, age=int(env.grid[bl, ba, r, h]),
                     travel=int(env.crane_dist(env.crane_pos, (bl, ba, r))),
                     on_top=int(heights[bl, ba, r] - 1 - h))
        else:
            bl, ba, r = pos
            below = env.grid[bl, ba, r][env.grid[bl, ba, r] >= 0]
            c.update(pos=[bl, ba, r, int(heights[bl, ba, r])],
                     oldest_below=int(below.max()) if below.size else None)
        candidates.append(c)
    limit = trained_age_limit(env.config)
    n_old = int((env.grid > limit).sum())
    return dict(candidates=candidates, age_limit=limit, n_beyond_age_limit=n_old,
                age_warning=(f"{n_old} container(s) older than the model's training range "
                             f"({limit} days); review its suggestion") if n_old else None)


def decide_with_reasons(session: Session, policy: Policy, order: Order
                        ) -> tuple[list[PlannedMove], dict]:
    """Let the policy choose where to store / which container to release for `order`; returns
    the crane moves and the explanation of the choice (see explain)."""
    env = build_env(session, policy, order.type)
    if not env.action_masks().any():
        raise NoValidAction("yard is full" if order.type == OrderType.INBOUND
                            else "no container in the yard")
    action = policy.act(env)
    why = explain(env, policy, action)
    return action_to_moves(env, action), why


def decide(session: Session, policy: Policy, order: Order) -> list[PlannedMove]:
    """Crane moves of the policy's choice for `order` (decide_with_reasons without the reasons)."""
    return decide_with_reasons(session, policy, order)[0]


def plan_override(session: Session, yard: Policy | YardConfig, order: Order, *,
                  container_no: str | None = None,
                  stack: tuple[int, int, int] | None = None) -> list[PlannedMove]:
    """Crane moves for the operator's own choice: the stack to store an inbound container on, or
    the container to release on an outbound order (relocations planned by the reshuffler).

    The choice must pass the same feasibility mask as the policy's actions.
    """
    env = build_env(session, yard, order.type)
    cfg, mask = env.config, env.action_masks()
    if order.type == OrderType.INBOUND:
        if stack is None:
            raise OperationError("choose a stack for an inbound order")
        bl, ba, r = stack
        if not (0 <= bl < cfg.n_blocks and 0 <= ba < cfg.n_bays and 0 <= r < cfg.n_rows):
            raise OperationError(f"no stack at {stack}")
        action = env.encode_inbound(bl, ba, r)
        if not mask[action]:
            raise OperationError(f"stack {stack} is full")
    else:
        if container_no is None:
            raise OperationError("choose a container for an outbound order")
        where = {c: p for p, c in occupancy(session).items()}.get(container_no)
        if where is None:
            raise OperationError(f"{container_no} is not in the yard")
        action = env.encode_outbound(*where)
        if not mask[action]:
            raise OperationError(f"{container_no} cannot be reached: not enough free slots outside "
                                 "its stack for the containers on top of it")
    return action_to_moves(env, action)
