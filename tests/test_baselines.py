"""Tests for the Planner baseline's release pricing."""
import dataclasses
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from baselines import planner_action  # noqa: E402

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
