"""Tests for the shared stack-shape geometry (depot.shape) and its use by the env."""
import numpy as np

from depot.env import DepotConfig, DepotEnv
from depot.shape import (block_rings, centre_depth, centre_minus_edge, profile_caps,
                         pyramid_targets, shape_deviation)


def test_rings_4x4():
    ring, inner = block_rings(4, 4)
    assert inner == 1
    assert ring.sum() == 4 and (ring[1:3, 1:3] == 1).all()          # inner 2x2 is ring 1


def test_caps_drop_per_ring():
    caps = profile_caps(4, 4, 6, 1)
    assert (caps[1:3, 1:3] == 6).all() and (caps == 5).sum() == 12   # outer 12 stacks cap 5
    assert (profile_caps(4, 4, 6, 0) == 6).all()                     # step 0 = no cap
    assert profile_caps(5, 5, 2, 3).min() == 1                       # never below 1


def test_centre_depth():
    d = centre_depth(4, 4)
    assert d[0, 0] == 0.0 and d[1, 1] == 1.0
    assert (centre_depth(2, 2) == 0).all()                            # no inner ring


def test_env_exposes_caps_from_config():
    env = DepotEnv(DepotConfig(profile_step=1))
    assert np.array_equal(env.stack_caps, profile_caps(env.Ba, env.R, env.H, 1))
    assert (DepotEnv(DepotConfig(profile_step=0)).stack_caps == env.H).all()


def test_pyramid_targets_sum_to_box_count():
    targets, floor = pyramid_targets(4, 4, 6, 1)
    assert np.allclose(targets.reshape(len(targets), -1).sum(axis=1), np.arange(97))
    assert np.allclose(targets[96], 6) and floor[96] == 0          # full block: flat, no loss
    assert np.allclose(targets[50][1:3, 1:3], 3.875)                # centre one tier above edge
    assert np.allclose(targets[50][0], 2.875)
    assert np.allclose(targets[4][1:3, 1:3], 1) and np.allclose(targets[4][0], 0)
    flat, _ = pyramid_targets(4, 4, 6, 0)                           # step 0 = flat target
    assert np.allclose(flat[40], 2.5)


def test_shape_deviation_zero_for_best_pyramid_and_counts_towers():
    targets, floor = pyramid_targets(4, 4, 6, 1)
    pyramid = np.full((1, 4, 4), 3)
    pyramid[0, 1:3, 1:3] = 4                                        # 52 boxes: exact targets
    assert np.isclose(shape_deviation(pyramid, targets, floor)[0], 0)
    flat = np.full((1, 4, 4), 3)
    flat[0, 0, :] = 4                                               # 52 boxes, extra on an edge
    assert np.isclose(shape_deviation(flat, targets, floor)[0], 8)  # 4 centre short, 4 edge over
    rounded = np.full((1, 4, 4), 3)
    rounded[0, 1:3, 1:3] = 4
    rounded[0, 0, :2] = 2                                           # 50 boxes, can't be exact
    assert np.isclose(shape_deviation(rounded, targets, floor)[0], 0)


def test_centre_minus_edge():
    h = np.zeros((2, 4, 4), dtype=int)
    h[0] = 3
    h[0, 1:3, 1:3] = 4                                              # block 1 empty: ignored
    assert np.isclose(centre_minus_edge(h, 4, 4), 1.0)


def test_env_shape_targets_follow_profile_step():
    env = DepotEnv(DepotConfig(profile_step=1))
    assert np.allclose(env.shape_targets, pyramid_targets(env.Ba, env.R, env.H, 1)[0])


def test_rings_long_thin_blocks_rise_and_fall_along_their_length():
    ring, inner = block_rings(2, 7)                                 # 2 bays: no middle across
    assert inner == 3 and (ring == [0, 1, 2, 3, 2, 1, 0]).all()
    ring_t, inner_t = block_rings(7, 2)                             # same block turned round
    assert inner_t == 3 and np.array_equal(ring_t, ring.T)
    assert (block_rings(1, 5)[0] == [0, 1, 2, 1, 0]).all()          # the depot's 1-bay blocks


def test_rings_square_and_degenerate_blocks():
    ring, inner = block_rings(7, 7)
    assert inner == 3 and ring[3, 3] == 3 and ring[0].max() == 0 and ring[1, 1:6].tolist() == [1] * 5
    ring, inner = block_rings(3, 7)                                 # a ridge along the middle bay
    assert inner == 1 and ring[1, 1:6].tolist() == [1] * 5 and ring[0].max() == 0
    ring, inner = block_rings(2, 2)                                 # no middle at all: flat
    assert inner == 0 and (ring == 0).all()
    assert (centre_depth(2, 7)[0] == np.array([0, 1, 2, 3, 2, 1, 0]) / 3).all()
