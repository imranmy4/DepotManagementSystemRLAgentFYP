"""Tests for the release choice of the Planner and NoDig baselines."""
import dataclasses
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from baselines import nodig_action, planner_action  # noqa: E402

from depot.env import DepotConfig, DepotEnv


def _exhaustive_best(env):
    """Release scores with every candidate's relocations planned (no pruning)."""
    rc = env.reward_calc
    valid = np.flatnonzero(env.action_masks())
    scores = []
    for a in valid:
        _, bl, ba, r, h = env.decode_action(a)
        age = int(env.grid[bl, ba, r, h])
        moves = env.plan_relocations(bl, ba, r, h)
        dist = env.crane_dist(env.crane_pos, (bl, ba, r))
        scores.append(rc.release_bonus(age) + rc.travel_penalty(dist)
                      + rc.reshuffle_penalty([m[0] for m in moves]))
    scores = np.array(scores)
    ages = np.array([int(env.grid[tuple(env.decode_action(a)[1:])]) for a in valid])
    if (ages > rc.config.max_age).any():
        scores = np.where(ages > rc.config.max_age, scores, -np.inf)
    return valid, scores


def test_planner_release_matches_exhaustive_pricing():
    """The pruned search picks an action with the best true score, under both reshufflers."""
    for reshuffler in ("minmax", "ranked"):
        cfg = DepotConfig(warmstart=0.8, warmstart_age_mean=60, warmstart_age_max=365,
                          max_in=0, max_out=5, n_ticks=3, reshuffler=reshuffler)
        env = DepotEnv(cfg)
        for seed in range(6):
            env.reset(seed=seed)
            if env.mode != 1:
                continue
            grid_before = env.grid.copy()
            a = planner_action(env, np.random.default_rng(0))
            assert np.array_equal(env.grid, grid_before)          # planning leaves the yard as is
            valid, scores = _exhaustive_best(env)
            assert np.isclose(scores[list(valid).index(a)], scores.max())


def test_nodig_picks_the_best_top_container():
    """NoDig plays whole episodes without a reshuffle, each release the best-priced top container
    (among overdue top containers when there are any); a buried overdue one is left alone."""
    env = DepotEnv(DepotConfig(warmstart=0.8, warmstart_age_mean=20, warmstart_age_max=60, n_ticks=5))
    rc, rng, releases = env.reward_calc, np.random.default_rng(0), 0
    rc.config.max_age = 30
    for seed in range(3):
        env.reset(seed=seed)
        done = False
        while not done:
            action = nodig_action(env, rng)
            if env.mode == 1:
                price = {}
                for bl, ba, r in np.argwhere((env.grid >= 0).any(axis=3)):
                    h = env._stack_height(bl, ba, r) - 1
                    age = int(env.grid[bl, ba, r, h])
                    price[bl, ba, r, h] = (age > 30, rc.release_bonus(age) + rc.travel_penalty(
                        env.crane_dist(env.crane_pos, (bl, ba, r))))
                chosen, best = price[env.decode_action(action)[1:]], max(price.values())
                assert chosen[0] == best[0] and np.isclose(chosen[1], best[1])
                releases += 1
            _, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
    assert releases > 0
