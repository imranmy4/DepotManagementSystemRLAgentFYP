"""Tests for the reward terms and how the env applies them."""
import configparser

import numpy as np
import pytest

from depot.config import load_dataclass
from depot.env import DepotEnv, DepotConfig
from depot.reward import RewardConfig


def fresh_env(reward_config=None, **cfg):
    env = DepotEnv(DepotConfig(**cfg), reward_config=reward_config)
    env.reset(seed=0)
    return env


def test_burial_free_on_empty_stack():
    env = fresh_env(RewardConfig(w_burial=1.0))
    env.grid[0, 0, 0, :] = -1
    env.grid[0, 0, 0, 0] = 0                 # the container just placed
    assert env.reward_calc.burial_penalty(0, 0, 0) == 0.0


def test_burial_scales_with_oldest_below():
    env = fresh_env(RewardConfig(w_burial=1.0, burial_cap=100))
    env.grid[0, 0, 0, :] = -1
    env.grid[0, 0, 0, :4] = [3, 7, 2, 0]     # new container (0) on top; oldest below = 7
    assert env.reward_calc.burial_penalty(0, 0, 0) == -8.0


def test_burial_on_fresh_stack_still_costs():
    env = fresh_env(RewardConfig(w_burial=2.0))
    env.grid[0, 0, 0, :] = -1
    env.grid[0, 0, 0, :2] = [0, 0]
    assert env.reward_calc.burial_penalty(0, 0, 0) == -2.0


def test_burial_cap_limits_penalty():
    env = fresh_env(RewardConfig(w_burial=1.0, burial_cap=5))
    env.grid[0, 0, 0, :] = -1
    env.grid[0, 0, 0, :2] = [20, 0]
    assert env.reward_calc.burial_penalty(0, 0, 0) == -6.0, "Capped at 5 -> -(5 + 1)"
    env.grid[0, 0, 0, :2] = [3, 0]
    assert env.reward_calc.burial_penalty(0, 0, 0) == -4.0, "Below the cap is unchanged"


def test_inbound_step_on_empty_stack_has_no_burial():
    env = fresh_env(RewardConfig(w_burial=2.0, w_cliff=0.0))
    env.grid[:] = -1
    env.mode, env.n_in_remaining, env.n_out_remaining = 0, 2, 0
    _, _, _, _, info = env.step(0)            # inbound into empty stack (0, 0, 0)
    assert info["reward_breakdown"]["burial"] == 0.0


def test_dwell_reward_is_log_of_age():
    env = fresh_env(RewardConfig(w_dwell=2.0))
    assert env.reward_calc.dwell_reward(0) == 0.0
    assert np.isclose(env.reward_calc.dwell_reward(5), 2.0 * np.log(6))


def test_default_weights_follow_operator_ranking():
    """Full travel range < one reshuffle; full age range (0-365 days) < full travel range."""
    env = fresh_env()
    c, max_dist = env.reward_calc.config, 3 + 3 + 3       # 2x3 block grid, 4x4 bays/rows
    assert c.w_travel * max_dist < c.w_reshuffle * c.reshuffle_mult_same
    assert env.reward_calc.dwell_reward(365) < c.w_travel * max_dist


def test_travel_penalty_linear():
    env = fresh_env(RewardConfig(w_travel=0.5))
    assert env.reward_calc.travel_penalty(0) == 0.0
    assert env.reward_calc.travel_penalty(4) == -2.0


def test_reshuffle_penalty_scales_with_count():
    env = fresh_env(RewardConfig(w_reshuffle=2.0))
    assert env.reward_calc.reshuffle_penalty([]) == 0.0
    assert env.reward_calc.reshuffle_penalty([0, 0, 0]) == -6.0


def test_reshuffle_penalty_scales_with_scope():
    env = fresh_env(RewardConfig(w_reshuffle=1.0, reshuffle_mult_same=1.0,
                                 reshuffle_mult_adjacent=2.0, reshuffle_mult_far=4.0))
    assert env.reward_calc.reshuffle_penalty([0, 1, 3]) == -7.0


def test_tick_penalty_zero_when_empty_yard():
    env = fresh_env()
    env.grid[:] = -1
    assert env.reward_calc.tick_penalty() == 0.0


def test_tick_penalty_is_mean_log_age():
    env = fresh_env(RewardConfig(w_mean_idle=1.0))
    env.grid[:] = -1
    env.grid[0, 0, 0, 0] = 4
    env.grid[1, 1, 1, 0] = 8
    assert np.isclose(env.reward_calc.tick_penalty(), -(np.log(5) + np.log(9)) / 2)


def test_overdue_containers_charged_per_tick():
    env = fresh_env(RewardConfig(w_mean_idle=0.0, max_age=90, w_overdue=1.0))
    env.grid[:] = -1
    env.grid[0, 0, 0, :3] = [120, 95, 10]
    assert env.reward_calc.tick_penalty() == -2.0


def test_overdue_charge_scales_with_lateness():
    env = fresh_env(RewardConfig(w_mean_idle=0.0, max_age=90, w_overdue=2.0, overdue_scale=30))
    env.grid[:] = -1
    env.grid[0, 0, 0, :3] = [120, 95, 10]       # 30 and 5 days late, one not overdue
    assert np.isclose(env.reward_calc.tick_penalty(), -2.0 * (1 + 30 / 30 + 1 + 5 / 30))


def test_shape_penalty_charges_tiers_off_the_pyramid():
    env = fresh_env(RewardConfig(w_mean_idle=0.0, w_overdue=0.0, w_shape=0.5))
    env.grid[:] = -1
    env.grid[0, :, :, :3] = 1
    env.grid[0, 1:3, 1:3, 3] = 1                                # 52 boxes, exact pyramid
    assert np.isclose(env.reward_calc.tick_penalty(), 0.0)
    env.grid[0, 1:3, 1:3, 3] = -1
    env.grid[0, 0, :, 3] = 1                                    # same count, extra row on an edge
    assert np.isclose(env.reward_calc.tick_penalty(), -0.5 * 8)


def test_shape_penalty_off_by_default():
    env = fresh_env()
    assert env.reward_calc.config.w_shape == 0 and env.reward_calc.shape_penalty() == 0.0


def test_center_bonus_on_inner_ring_only():
    env = fresh_env(RewardConfig(w_center=1.5))
    env.grid[:] = -1
    _, centre = env.reward_calc.compute_inbound_step(0, 1, 1)
    _, edge = env.reward_calc.compute_inbound_step(0, 0, 2)
    assert centre["center"] == 1.5 and edge["center"] == 0.0
    assert fresh_env().reward_calc.center_bonus(1, 1) == 0.0      # off by default


def test_every_skipped_tick_is_penalised():
    """A step that ends several ticks pays the idle penalty of each, as containers age."""
    env = fresh_env(RewardConfig(w_mean_idle=1.0), n_ticks=30)
    env.grid[:] = -1
    env.grid[0, 0, 0, 0] = 10
    env._tick_penalty = 0.0
    env._end_tick()
    env._end_tick()
    assert np.isclose(env._tick_penalty, -(np.log(12) + np.log(13)))
    assert env.grid[0, 0, 0, 0] == 12


def test_reset_skipped_ticks_age_containers():
    env = DepotEnv(DepotConfig(warmstart=0.5, max_in=0, max_out=0, n_ticks=5))
    env.reset(seed=0)                        # no demand: every tick is skipped
    assert env.tick == 5
    assert env.grid[env.grid >= 0].min() == 5
    assert env._tick_penalty == 0.0


def test_step_returns_breakdown_in_info():
    env = fresh_env(n_ticks=5)
    action = int(env.np_random.choice(np.flatnonzero(env.action_masks())))
    _, _, _, _, info = env.step(action)
    assert len(info["reward_breakdown"]) > 0


def test_cliff_penalty_tower():
    env = fresh_env(RewardConfig(w_cliff=1.0, cliff_tol=1))
    env.grid[:] = -1
    env.grid[0, 1, 1, :4] = 0        # tower of 4 in the middle of an empty block
    # 4 neighbours each 4 tiers lower -> excess 3 each, mean 3
    assert env.reward_calc.cliff_penalty(0, 1, 1) == -3.0
    # A stack lower than its neighbours (a pit) is not penalised
    assert env.reward_calc.cliff_penalty(0, 0, 1) == 0.0
    env.grid[0, 1, 1, 1:] = -1       # tower now height 1: within tolerance
    assert env.reward_calc.cliff_penalty(0, 1, 1) == 0.0


def test_outbound_step_has_no_shape_term():
    env = fresh_env()
    _, breakdown = env.reward_calc.compute_outbound_step(10, 2, [0])
    assert set(breakdown) == {"dwell", "late", "travel", "reshuffle"}


def test_cliff_ignores_other_blocks():
    env = fresh_env(RewardConfig(w_cliff=1.0, cliff_tol=0))
    env.grid[:] = -1
    env.grid[1, :, :, :] = 0         # block 1 full; block 0 empty
    env.grid[0, 3, 0, 0] = 0         # edge stack of block 0, next to block 1 in index order
    # Only in-block neighbours (all empty) count: corner, 2 neighbours x gap 1, mean 1
    assert env.reward_calc.cliff_penalty(0, 3, 0) == -1.0


def test_cliff_same_cost_corner_edge_centre():
    """A stack 2 tiers above all its neighbours pays the same wherever it is."""
    env = fresh_env(RewardConfig(w_cliff=15.0, cliff_tol=1))
    costs = []
    for s in [(0, 0), (0, 1), (1, 1)]:              # corner, edge, centre
        env.grid[:] = -1
        env.grid[0, :, :, :3] = 0                   # flat block at height 3
        env.grid[0, s[0], s[1], :5] = 0             # this stack at height 5
        costs.append(env.reward_calc.cliff_penalty(0, *s))
    assert costs == [-15.0, -15.0, -15.0], costs


def test_unknown_reward_setting_is_refused():
    """A typo or a removed term in a config must fail loudly, not be ignored."""
    parser = configparser.ConfigParser()
    parser["reward"] = {"w_burial": "2.0", "w_height": "0.0"}
    with pytest.raises(KeyError, match="w_height"):
        load_dataclass(RewardConfig, parser, "reward")


def test_late_bonus_ramps_from_onset_to_deadline():
    rc = DepotEnv(DepotConfig(), RewardConfig(w_late=3.0, late_onset_frac=0.6,
                                               max_age=150)).reward_calc
    assert rc.late_bonus(0) == 0.0 and rc.late_bonus(90) == 0.0       # below / at the onset
    assert np.isclose(rc.late_bonus(120), 1.5)                          # halfway: half of w_late
    assert np.isclose(rc.late_bonus(150), 3.0)                          # deadline: one reshuffle
    assert np.isclose(rc.late_bonus(400), 3.0)                          # capped after it


def test_late_bonus_scales_with_the_deadline():
    rc = DepotEnv(DepotConfig(), RewardConfig(w_late=3.0, late_onset_frac=0.6,
                                               max_age=14)).reward_calc
    assert rc.late_bonus(8) == 0.0                                      # onset 0.6 x 14 = 8.4 d
    assert np.isclose(rc.late_bonus(14), 3.0)


def test_late_bonus_off_by_default_and_in_outbound_breakdown():
    assert RewardConfig().w_late == 0.0                                 # old snapshots unchanged
    rc = DepotEnv(DepotConfig(), RewardConfig(w_late=3.0, max_age=150)).reward_calc
    total, parts = rc.compute_outbound_step(150, 0, [])
    assert np.isclose(parts["late"], 3.0)
    assert np.isclose(total, parts["dwell"] + 3.0)
