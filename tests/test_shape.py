"""Tests for the shared stack-shape geometry (depot.shape) and its use by the env."""
import numpy as np

from depot.env import DepotConfig, DepotEnv
from depot.shape import block_rings, centre_depth, profile_caps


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
