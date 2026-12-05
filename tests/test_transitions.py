import numpy as np
from depot.env import DepotEnv, DepotConfig


def fresh_env(seed=0, **cfg):
    env = DepotEnv(DepotConfig(**cfg))
    env.reset(seed=seed)
    return env


def test_inbound_places_at_lowest_free_tier():
    env = fresh_env()
    env.mode = 0
    env.n_in_remaining = 5  # ensure room to act

    env._apply_inbound(0, 0, 0)
    assert env.grid[0, 0, 0, 0] == 0, "First placement should be at tier 0"
    assert env.grid[0, 0, 0, 1] == -1, "Tier 1 should still be empty"

    env._apply_inbound(0, 0, 0)
    assert env.grid[0, 0, 0, 1] == 0, "Second placement should be at tier 1"
    print("Inbound places at lowest free tier ✓")


def test_inbound_decrements_queue():
    env = fresh_env()
    env.mode = 0
    env.n_in_remaining = 3
    env._apply_inbound(1, 1, 1)
    assert env.n_in_remaining == 2
    print("Inbound decrements n_in_remaining ✓")


def test_outbound_removes_container():
    env = fresh_env()
    env.mode = 1
    env.n_out_remaining = 5
    env.grid[0, 0, 0, 0] = 7

    env._apply_outbound(0, 0, 0, 0)
    assert env.grid[0, 0, 0, 0] == -1, "Slot should be empty after retrieval"
    assert env.n_out_remaining == 4
    print("Outbound removes container and decrements queue ✓")


def test_outbound_crane_distance():
    env = fresh_env()
    env.mode = 1
    env.n_out_remaining = 5
    env.crane_pos = np.array([0, 0, 0], dtype=np.int32)
    env.grid[2, 1, 3, 0] = 5

    dist, _, _moves = env._apply_outbound(2, 1, 3, 0)
    assert dist == 2 + 1 + 3, f"Expected Manhattan distance 6, got {dist}"
    assert (env.crane_pos == [2, 1, 3]).all(), "Crane position should update"
    print("Outbound crane travel ✓")


def test_tick_advance_ages_containers():
    env = fresh_env()
    env.grid[0, 0, 0, 0] = 0
    env.grid[1, 1, 1, 0] = 3
    initial_tick = env.tick

    env._advance_tick()

    assert env.grid[0, 0, 0, 0] == 1, "Container should age by 1"
    assert env.grid[1, 1, 1, 0] == 4
    assert env.tick > initial_tick
    print("Tick advance ages occupied slots ✓")


def test_empty_slots_not_aged():
    env = fresh_env()
    env.grid[:] = -1
    env._advance_tick()
    assert (env.grid == -1).all(), "Empty slots should stay at -1"
    print("Tick advance leaves empty slots alone ✓")


def test_mode_switches_when_outbound_queue_empties():
    env = fresh_env()
    env.mode = 1
    env.n_out_remaining = 1
    env.n_in_remaining = 2
    env.grid[0, 0, 0, 0] = 1

    env._apply_outbound(0, 0, 0, 0)
    env._update_mode_or_advance()

    assert env.mode == 0, "Should switch to inbound when outbound queue empty"
    print("Mode switches outbound → inbound ✓")


def test_mode_switches_when_inbound_queue_empties():
    env = fresh_env()
    env.mode = 0
    env.n_in_remaining = 1
    env.n_out_remaining = 2
    env.grid[0, 0, 0, 0] = 1  # so yard has containers for outbound mode

    env._apply_inbound(1, 1, 1)
    env._update_mode_or_advance()

    assert env.mode == 1, "Should switch to outbound when inbound queue empty"
    print("Mode switches inbound → outbound ✓")


def test_tick_advances_when_both_queues_empty():
    env = fresh_env()
    env.mode = 0
    env.n_in_remaining = 1
    env.n_out_remaining = 0
    initial_tick = env.tick

    env._apply_inbound(0, 0, 0)
    env._update_mode_or_advance()

    assert env.tick > initial_tick, "Tick should advance when both queues empty"
    print("Tick advances when both queues empty ✓")


def test_full_episode_runs_to_termination():
    """Sanity check: random valid actions complete an episode without crashing."""
    env = fresh_env(n_ticks=10)
    done = False
    steps = 0

    while not done:
        mask = env.action_masks()
        if not mask.any():
            # No valid action — force tick advance (edge case, Step 3 doesn't handle full yard)
            env._advance_tick()
            done = env.tick >= env.config.n_ticks
            continue
        valid_actions = np.where(mask)[0]
        action = int(env.np_random.choice(valid_actions))
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        steps += 1
        assert steps < 10000, "Episode running too long, likely infinite loop"

    assert env.tick >= env.config.n_ticks
    print(f"Full episode ran to termination in {steps} steps ✓")


def test_episode_end_is_truncated_not_terminated():
    """n_ticks is a training cut-off, not the end of the depot: PPO bootstraps the last state."""
    env = fresh_env(n_ticks=3)
    terminated = truncated = False
    while not (terminated or truncated):
        mask = env.action_masks()
        _, _, terminated, truncated, _ = env.step(int(np.flatnonzero(mask)[0]))
    assert truncated and not terminated
    assert env.tick >= env.config.n_ticks


def test_tick_not_in_observation():
    """Scalars are mode, crane (3), occupancy, mean and std age: tick does not change the obs."""
    env = fresh_env(n_ticks=30)
    obs = env._get_obs()
    env.tick += 7
    assert np.array_equal(obs, env._get_obs())


if __name__ == "__main__":
    test_inbound_places_at_lowest_free_tier()
    test_inbound_decrements_queue()
    test_outbound_removes_container()
    test_outbound_crane_distance()
    test_tick_advance_ages_containers()
    test_empty_slots_not_aged()
    test_mode_switches_when_outbound_queue_empties()
    test_mode_switches_when_inbound_queue_empties()
    test_tick_advances_when_both_queues_empty()
    test_full_episode_runs_to_termination()
    print("\nAll transition tests passed ✓")

def test_sorted_warmstart_oldest_at_bottom():
    from depot.env import DepotConfig, DepotEnv
    env = DepotEnv(DepotConfig(warmstart=0.6, warmstart_age_mean=29, warmstart_age_max=90))
    env.reset(seed=3)
    g = env.grid
    assert abs((g >= 0).mean() - 0.6) < 0.01
    assert g.max() <= 90 and g[g >= 0].mean() > 5
    occ = g >= 0
    # Within each stack, occupied tiers are contiguous from the bottom and ages never increase upward.
    assert (occ[..., 1:] <= occ[..., :-1]).all()
    both = occ[..., 1:] & occ[..., :-1]
    assert (g[..., 1:][both] <= g[..., :-1][both]).all()


def test_warmstart_fill_range_drawn_per_episode():
    from depot.env import DepotConfig, DepotEnv
    env = DepotEnv(DepotConfig(warmstart=0.0, warmstart_max=0.95, warmstart_age_mean=29,
                               max_in=0, max_out=0, n_ticks=1))
    fills = []
    for seed in range(40):
        env.reset(seed=seed)
        fills.append((env.grid >= 0).mean())
    assert min(fills) < 0.2 and max(fills) > 0.75 and max(fills) <= 0.951


def test_age_mean_drawn_per_episode():
    from depot.env import DepotConfig, DepotEnv
    env = DepotEnv(DepotConfig(warmstart=0.5, warmstart_age_mean=5, warmstart_age_mean_max=90,
                               warmstart_age_max=365, max_in=0, max_out=0, n_ticks=1))
    means = []
    for seed in range(30):
        env.reset(seed=seed)
        means.append(env.ep_age_mean)
    assert min(means) < 25 and max(means) > 70 and all(5 <= m <= 90 for m in means)
    assert env.grid.max() <= 365 + 1


def test_warmstart_inverted_pairs():
    """Each affected stack has exactly one adjacent pair swapped; contents and fill unchanged."""
    from depot.env import DepotConfig, DepotEnv
    env = DepotEnv(DepotConfig(warmstart=0.6, warmstart_age_mean=40, warmstart_age_max=365,
                               warmstart_inverted_max=1.0, max_in=0, max_out=0, n_ticks=1))
    shares = []
    for seed in range(10):
        env.reset(seed=seed)
        g = env.grid
        occ = g >= 0
        assert (occ[..., 1:] <= occ[..., :-1]).all()                 # still filled bottom-up
        inv = occ[..., 1:] & occ[..., :-1] & (g[..., 1:] > g[..., :-1])
        assert (inv.sum(axis=3) <= 1).all()                          # at most one pair per stack
        multi = occ.sum(axis=3) >= 2
        shares.append((inv.sum(axis=3)[multi] > 0).mean())
    assert max(shares) > 0.3 and min(shares) < max(shares)           # drawn per episode


def test_warmstart_inverted_off_keeps_stacks_sorted():
    from depot.env import DepotConfig, DepotEnv
    env = DepotEnv(DepotConfig(warmstart=0.6, warmstart_age_mean=40, warmstart_inverted_max=0.0))
    env.reset(seed=3)
    g = env.grid
    both = (g[..., 1:] >= 0) & (g[..., :-1] >= 0)
    assert (g[..., 1:][both] <= g[..., :-1][both]).all()


def test_episode_length_drawn_per_episode():
    from depot.env import DepotConfig, DepotEnv
    env = DepotEnv(DepotConfig(n_ticks=5, n_ticks_max=9, max_in=2, max_out=2))
    lengths = set()
    for seed in range(30):
        env.reset(seed=seed)
        assert 5 <= env.ep_n_ticks <= 9
        lengths.add(env.ep_n_ticks)
        done = False
        while not done:
            _, _, te, tr, _ = env.step(int(np.flatnonzero(env.action_masks())[0]))
            done = te or tr
        assert tr and env.tick >= env.ep_n_ticks
    assert len(lengths) > 2


def test_defaults_keep_fixed_length_and_no_reverting_demand():
    from depot.env import DepotConfig, DepotEnv
    env = DepotEnv(DepotConfig(n_ticks=7))                 # old snapshots: features off
    env.reset(seed=0)
    assert env.ep_n_ticks == 7 and env.ep_target_fill == 0.0


def test_demand_reverts_towards_target_fill():
    """From a nearly full and from an empty yard, the fill moves towards the target."""
    from depot.env import DepotConfig, DepotEnv
    for start in (0.9, 0.0):
        env = DepotEnv(DepotConfig(warmstart=start, warmstart_age_mean=20, n_ticks=80,
                                   max_in=10, max_out=10, demand_target_fill=0.5,
                                   demand_pull=2.0))
        ends = []
        for seed in range(5):
            env.reset(seed=seed)
            done = False
            while not done:
                _, _, te, tr, _ = env.step(int(np.flatnonzero(env.action_masks())[0]))
                done = te or tr
            ends.append((env.grid >= 0).mean())
        assert abs(np.mean(ends) - 0.5) < abs(start - 0.5) - 0.2
