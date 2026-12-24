"""Tests for yards with 20 ft and 40 ft blocks (DepotConfig.blocks_40ft)."""
import numpy as np
import pytest
import torch as th

from depot.env import DepotConfig, DepotEnv
from depot.policy import SlotNetwork
from depot.reward import RewardConfig

YARD = dict(n_blocks=6, block_rows=1, n_bays=2, n_rows=4, n_tiers=3, max_in=12, max_out=12,
            warmstart=0.0, warmstart_max=0.95, warmstart_age_mean=10, warmstart_age_max=60,
            blocks_40ft="1,4", frac_40=0.34)


def make(reshuffler="ranked", **kw):
    return DepotEnv(DepotConfig(**{**YARD, "reshuffler": reshuffler, **kw}))


def boxes_per_size(env):
    return env._stock().astype(int)


@pytest.mark.parametrize("reshuffler", ["ranked", "minmax"])
def test_random_play_keeps_sizes_apart(reshuffler):
    env, rng = make(reshuffler), np.random.default_rng(0)
    relocated = 0
    for seed in range(6):
        env.reset(seed=seed)
        done = False
        while not done:
            mask, size, inbound = env.action_masks(), env.order_size, env.mode == 0
            assert mask.any()
            for a in np.flatnonzero(mask):
                assert env.block_size[env.decode_action(a)[1]] == size
            before, action = boxes_per_size(env), int(rng.choice(np.flatnonzero(mask)))
            kind, bl, *rest = env.decode_action(action)
            if not inbound:
                moves = env.plan_relocations(bl, *rest)
                relocated += len(moves)
                assert all(env.block_size[m[5]] == size for m in moves)
            _, _, _, done, _ = env.step(action)
            expected = before.copy()
            expected[size] += 1 if inbound else -1
            assert (boxes_per_size(env) == expected).all()
            assert (env.grid[~env.exists] == -1).all()
            assert len(env._in_sizes) == env.n_in_remaining
            assert len(env._out_sizes) == env.n_out_remaining
    assert relocated > 0


def test_40ft_block_holds_half_as_many_boxes():
    env = make()
    stacks = env.exists.sum(axis=(1, 2))
    assert stacks.tolist() == [8, 4, 8, 8, 4, 8]
    assert env._capacity().tolist() == [4 * 8 * 3, 2 * 4 * 3]
    env.grid = np.full((env.B, env.Ba, env.R, env.H), -1)
    env.mode, env._in_sizes = 0, [1]
    spots = [env.decode_action(a)[1:] for a in np.flatnonzero(env.action_masks())]
    assert spots == [(bl, 0, r) for bl in (1, 4) for r in range(4)]


def test_missing_bay_is_not_a_low_neighbour():
    env = DepotEnv(DepotConfig(**YARD), reward_config=RewardConfig(w_cliff=1.0, cliff_tol=0))
    env.reset(seed=0)
    env.grid[:] = -1
    env.grid[[0, 1], 0, :, 0] = 1                 # one full row line in a 20 ft and a 40 ft block
    assert env.reward_calc.cliff_penalty(1, 0, 1) == 0.0     # level with its real neighbours
    assert env.reward_calc.cliff_penalty(0, 0, 1) < 0.0      # the second 20 ft bay is empty


def test_full_40ft_block_is_on_its_pyramid_target():
    env = make()
    heights = np.where(env.exists, env.H, 0)
    assert env.shape_miss(heights) == pytest.approx(np.zeros(env.B))
    assert env.shape_miss(heights[1:2], [1]) == pytest.approx([0.0])


def test_demand_does_not_depend_on_the_policy():
    def play(pick):
        env = make()
        env.reset(seed=3)
        log, done = [], False
        while not done:
            log.append((env.tick, env.mode, env.order_size))
            _, _, _, done, _ = env.step(pick(np.flatnonzero(env.action_masks())))
        return log, env.dropped.copy()
    (a, drop_a), (b, drop_b) = play(lambda v: int(v[0])), play(lambda v: int(v[-1]))
    assert a == b and (drop_a == drop_b).all()


def test_order_without_a_box_of_its_size_is_dropped():
    env = make(warmstart_max=0.0)
    env.reset(seed=0)
    env.grid[:] = -1
    env.grid[0, 0, 0, 0] = 5                      # one 20 ft box
    env.dropped[:] = 0
    env.n_in_remaining, env._in_sizes = 0, []
    env.n_out_remaining, env._out_sizes = 3, [1, 0, 1]
    assert env._resolve_mode()
    assert env.mode == 1 and env.order_size == 0 and env.n_out_remaining == 1
    assert env.dropped.tolist() == [[0, 0], [0, 2]]


def test_buried_box_needs_room_in_blocks_of_its_size():
    env = make()
    env.reset(seed=0)
    env.grid[:] = -1
    env.grid[[1, 4], 0] = 9                       # 40 ft blocks full, 20 ft blocks empty
    env.mode, env.n_out_remaining, env._out_sizes = 1, 1, [1]
    slots = [env.decode_action(a) for a in np.flatnonzero(env.action_masks())]
    assert slots and all(bl in (1, 4) and h == env.H - 1 for _, bl, _, _, h in slots)


def test_observation_has_order_size_fill_and_block_sizes():
    env = make()
    obs, _ = env.reset(seed=1)
    extra = obs[-(3 + env.B):]
    assert extra[0] == env.order_size
    assert extra[1:3] == pytest.approx(env._stock() / env._capacity())
    assert extra[3:].tolist() == [0, 1, 0, 0, 1, 0]
    assert obs.shape == env.observation_space.shape


def test_one_size_has_no_extra_observation():
    one, two = make(blocks_40ft="", frac_40=0.0), make()
    assert two.obs_size == one.obs_size + 3 + two.B
    assert not one.mixed and one.same_size(0).all()


@pytest.mark.parametrize("kw", [dict(blocks_40ft="0,1,2,3,4,5"), dict(blocks_40ft="6"),
                                dict(blocks_40ft="1,1"), dict(frac_40=0.0),
                                dict(n_bays=1), dict(n_bays=4)])
def test_bad_settings_are_refused(kw):
    with pytest.raises(AssertionError):
        make(**kw)


def test_network_scores_depend_on_the_order_size():
    env = make()
    obs, _ = env.reset(seed=2)
    th.manual_seed(0)
    net = SlotNetwork((env.B, env.Ba, env.R, env.H), 8, max_age=RewardConfig().max_age,
                      position=True, mixed=True)
    a = th.as_tensor(obs).unsqueeze(0)
    b = a.clone()
    b[0, -(3 + env.B)] = 1 - b[0, -(3 + env.B)]
    logits, value = net(a)
    assert logits.shape == (1, env.n_actions) and value.shape == (1, 256)
    assert th.isfinite(logits).all()
    assert not th.allclose(logits, net(b)[0])
