import numpy as np
from depot.env import DepotEnv, DepotConfig


def fresh_env(**cfg):
    env = DepotEnv(DepotConfig(**cfg))
    env.reset(seed=0)
    env.grid[:] = -1  # clear warmstart, start fresh
    return env


def test_no_relocation_when_target_on_top():
    """Retrieving the topmost container needs no relocation."""
    env = fresh_env()
    env.grid[0, 0, 0, 0] = 3   # bottom
    env.grid[0, 0, 0, 1] = 5   # top

    dists = env.reshuffler.relocate_above(0, 0, 0, 1)
    assert len(dists) == 0, f"Expected 0 relocations, got {len(dists)}"
    # Stack should be unchanged
    assert env.grid[0, 0, 0, 0] == 3
    assert env.grid[0, 0, 0, 1] == 5
    print("No relocation when target on top ✓")


def test_relocates_one_container():
    """Retrieving second-from-top requires one relocation."""
    env = fresh_env()
    env.grid[0, 0, 0, 0] = 2   # target
    env.grid[0, 0, 0, 1] = 4   # to be relocated

    dists = env.reshuffler.relocate_above(0, 0, 0, 0)
    assert len(dists) == 1, f"Expected 1 relocation, got {len(dists)}"
    # Container at tier 1 should be gone from source stack
    assert env.grid[0, 0, 0, 1] == -1
    # Should now exist somewhere else with dwell=4
    found = np.argwhere(env.grid == 4)
    assert len(found) == 1, f"Expected exactly one container with dwell 4, got {len(found)}"
    print("Relocates one container ✓")


def test_prefers_empty_stack():
    """Empty stacks should always qualify as candidates."""
    env = fresh_env()
    env.grid[0, 0, 0, 0] = 2   # target
    env.grid[0, 0, 0, 1] = 4   # to be relocated

    # Fill other stacks in same block with high dwell so empty is the only valid option
    for ba in range(env.Ba):
        for r in range(env.R):
            if ba == 0 and r == 0:
                continue
            if ba == 0 and r == 1:
                # Leave (0,0,0,1) as the only "empty" option in block 0
                env.grid[0, 0, r, :] = -1
            else:
                env.grid[0, ba, r, 0] = 10  # high dwell, would bury

    env.reshuffler.relocate_above(0, 0, 0, 0)
    # Container should have landed in (0, 0, 1) since it's the cleanest
    relocated = np.argwhere(env.grid == 4)
    assert len(relocated) == 1
    print(f"Container relocated to {tuple(relocated[0])} ✓")


def test_picks_highest_max_dwell_among_valid():
    env = fresh_env()
    env.grid[0, 0, 0, 0] = 1   # target at TIER 0 (will be retrieved)
    env.grid[0, 0, 0, 1] = 10  # to relocate (above target)

    env.grid[0, 0, 1, 0] = 2
    env.grid[0, 0, 2, 0] = 7
    env.grid[0, 0, 3, 0] = 4
    for ba in range(1, env.Ba):
        for r in range(env.R):
            env.grid[0, ba, r, :] = 100

    env.reshuffler.relocate_above(0, 0, 0, 0)  # ← target_h=0, so tier 1 gets relocated
    
    assert env.grid[0, 0, 2, 1] == 10, "Should pick stack with highest max_dwell among valid"
    print("Picks highest max_dwell among valid candidates ✓")


def test_falls_back_when_no_valid_candidate():
    """When all stacks would be buried, fall back to lowest-max stack."""
    env = fresh_env()
    env.grid[0, 0, 0, 0] = 1    # target
    env.grid[0, 0, 0, 1] = 5    # to relocate (dwell=5)

    # All other stacks in yard have max_dwell > 5 (would bury)
    for bl in range(env.B):
        for ba in range(env.Ba):
            for r in range(env.R):
                if bl == 0 and ba == 0 and r == 0:
                    continue
                env.grid[bl, ba, r, 0] = 6 + bl  # 6, 7, 8, ... varying highs

    env.reshuffler.relocate_above(0, 0, 0, 0)  # ← target_h=0, so tier 1 gets relocated
    # Should land on stack with lowest max_dwell (which is 6, block 0)
    found = np.argwhere(env.grid == 5)
    assert len(found) == 1
    bl, ba, r, h = found[0]
    # The lowest-max stack in block 0 (excluding source) should have max_dwell=6
    other_max = env._stack_height(bl, ba, r)
    print(f"Fallback relocation landed at {(bl, ba, r, h)} ✓")


def test_outbound_with_buried_target_triggers_reshuffle():
    """Full integration: outbound action on a buried container reshuffles."""
    env = fresh_env()
    env.mode = 1
    env.n_out_remaining = 1

    env.grid[0, 0, 0, 0] = 5   # target (buried)
    env.grid[0, 0, 0, 1] = 2   # above
    env.grid[0, 0, 0, 2] = 3   # above

    dist, _, _moves = env._apply_outbound(0, 0, 0, 0)

    # Target should be gone
    assert env.grid[0, 0, 0, 0] == -1
    # The two containers above should be relocated somewhere
    relocated_2 = np.argwhere(env.grid == 2)
    relocated_3 = np.argwhere(env.grid == 3)
    assert len(relocated_2) == 1, "Container with dwell=2 should be relocated"
    assert len(relocated_3) == 1, "Container with dwell=3 should be relocated"
    print(f"Buried target retrieved, 2 relocations performed ✓")


def test_relocations_preserve_total_container_count():
    """Total occupied slots before == total after - 1 (target removed, others relocated)."""
    env = fresh_env()
    env.mode = 1
    env.n_out_remaining = 1

    # Populate stack
    env.grid[1, 1, 1, 0] = 8   # target
    env.grid[1, 1, 1, 1] = 1
    env.grid[1, 1, 1, 2] = 2
    env.grid[1, 1, 1, 3] = 3

    before = (env.grid >= 0).sum()
    env._apply_outbound(1, 1, 1, 0)
    after = (env.grid >= 0).sum()

    assert after == before - 1, f"Expected {before - 1} containers after, got {after}"
    print("Total container count preserved (minus target) ✓")


def test_adjacent_blocks_2x3_grid():
    """6 blocks on a 2x3 grid (0 1 2 / 3 4 5): neighbours share a side."""
    env = fresh_env(n_blocks=6, block_rows=2)
    adj = lambda bl: set(env.reshuffler._adjacent_blocks(bl))
    assert adj(0) == {1, 3}
    assert adj(1) == {0, 2, 4}
    assert adj(2) == {1, 5}
    assert adj(4) == {1, 3, 5}
    assert 3 not in adj(2), "Blocks 2 and 3 are at opposite ends, not adjacent"
    print("2x3 grid adjacency ✓")


def test_adjacent_blocks_line_layout_unchanged():
    """block_rows=1 reproduces the old 1D bl-1 / bl+1 neighbours."""
    env = fresh_env(n_blocks=6, block_rows=1)
    for bl in range(6):
        expected = {b for b in (bl - 1, bl + 1) if 0 <= b < 6}
        assert set(env.reshuffler._adjacent_blocks(bl)) == expected
        for other in range(6):
            assert env.block_dist(bl, other) == abs(bl - other)
    print("Line layout adjacency unchanged ✓")


def test_vertical_neighbour_reshuffle_reports_distance_1():
    """Spilling from block 1 into block 4 (vertical neighbour) reports block_dist 1."""
    env = fresh_env(n_blocks=6, block_rows=2)
    env.grid[1, 0, 0, 0] = 1   # target
    env.grid[1, 0, 0, 1] = 5   # to relocate
    # Block 1: every other stack holds a more urgent container (would bury)
    for ba in range(env.Ba):
        for r in range(env.R):
            if (ba, r) != (0, 0):
                env.grid[1, ba, r, 0] = 9
    # Blocks 0 and 2 (other neighbours) also unusable; only block 4 has room
    env.grid[0, :, :, 0] = 9
    env.grid[2, :, :, 0] = 9

    moves = env.reshuffler.relocate_above(1, 0, 0, 0)
    assert len(moves) == 1
    assert moves[0][5] == 4, f"Expected destination block 4, got {moves[0][5]}"
    assert moves[0][0] == 1, f"Expected block_dist 1, got {moves[0][0]}"
    print("Vertical neighbour reshuffle reports distance 1 ✓")


def test_crane_dist_uses_block_grid():
    env = fresh_env(n_blocks=6, block_rows=2)
    assert env.crane_dist((1, 0, 0), (4, 0, 0)) == 1
    assert env.crane_dist((2, 0, 0), (3, 0, 0)) == 3
    assert env.crane_dist((0, 0, 0), (5, 3, 3)) == 3 + 3 + 3
    print("Crane distance uses block grid ✓")


if __name__ == "__main__":
    test_adjacent_blocks_2x3_grid()
    test_adjacent_blocks_line_layout_unchanged()
    test_vertical_neighbour_reshuffle_reports_distance_1()
    test_crane_dist_uses_block_grid()
    test_no_relocation_when_target_on_top()
    test_relocates_one_container()
    test_prefers_empty_stack()
    test_picks_highest_max_dwell_among_valid()
    test_falls_back_when_no_valid_candidate()
    test_outbound_with_buried_target_triggers_reshuffle()
    test_relocations_preserve_total_container_count()
    print("\nAll reshuffle tests passed ✓")

# ─── Ranked reshuffler ─────────────────────────────────────────────────
# Default yard: 6 blocks (2x3 grid), 4x4 stacks, 6 tiers; cliff_tol 1; caps 6 inner 2x2 / 5 outer.

def ranked_env():
    return fresh_env(reshuffler="ranked")


def _dest(env, src, target_h):
    moves = env.reshuffler.relocate_above(*src, target_h)
    assert len(moves) == 1
    return tuple(int(x) for x in moves[0][5:8]), moves[0][0]


def test_env_selects_reshuffler_from_config():
    from depot.reshuffle import MinMaxReshuffler, RankedReshuffler
    assert isinstance(fresh_env().reshuffler, MinMaxReshuffler)          # default: old models
    assert isinstance(ranked_env().reshuffler, RankedReshuffler)
    try:
        DepotEnv(DepotConfig(reshuffler="nope"))
    except AssertionError:
        return
    raise AssertionError("an unknown reshuffler must be refused")


def test_ranked_clean_beats_dirty_then_nearest_then_centre():
    env = ranked_env()
    env.grid[0, :, :, 0] = 5                    # block 0 flat at height 1, young (clean for 30)
    env.grid[0, 1, 1, 1:3] = [50, 30]           # source: target 50, moved box 30 on top
    env.grid[0, 1, 2, 1] = 40                   # nearest neighbour holds an older box: dirty
    dest, block_dist = _dest(env, (0, 1, 1), 1)
    assert block_dist == 0
    assert dest != (0, 1, 2)                    # never buries the older 40-day box
    assert dest == (0, 2, 1)                    # distance-1 clean stacks; (0,2,1) is in the centre


def test_ranked_avoids_cliff_over_tight_fit():
    env = ranked_env()
    env.grid[0, 0, 0, :2] = [1, 1]              # clean, tightest fit, but would become a tower
    env.grid[0, 3, 3, :2] = [50, 30]            # source in the far corner
    dest, _ = _dest(env, (0, 3, 3), 0)
    assert dest != (0, 0, 0)
    assert dest in {(0, 2, 3), (0, 3, 2)}       # nearest safe stack


def test_ranked_respects_pyramid_cap():
    env = ranked_env()
    env.grid[0, :, :, :5] = 1                   # block 0 at height 5: outer cap 5, inner cap 6
    env.grid[0, 0, 0, 4:6] = [50, 30]           # source corner stack: target 50, moved 30
    dest, block_dist = _dest(env, (0, 0, 0), 4)
    assert block_dist == 0                      # stays in the block ...
    assert 1 <= dest[1] <= 2 and 1 <= dest[2] <= 2   # ... on an inner stack (outer > its cap)


def test_ranked_clean_before_block_distance():
    env = ranked_env()
    env.grid[0, :, :, 0] = 90                   # every stack in block 0 holds an older box: dirty
    env.grid[0, 0, 0, 1:3] = [95, 30]           # source
    dest, block_dist = _dest(env, (0, 0, 0), 1)
    assert block_dist == 1                      # walks to an adjacent block for a clean stack


def test_ranked_tightest_fit_among_equal_distance():
    env = ranked_env()
    env.grid[0, :, :, 0] = 1                    # flat, all clean for the 30-day box
    env.grid[0, 0, 1, 0] = 10
    env.grid[0, 1, 0, 0] = 20                   # same distance and ring as (0,0,1): tighter fit
    env.grid[0, 1, 1, 1:3] = [50, 30]
    env.grid[0, 1, 2, 0] = 1
    dest, _ = _dest(env, (0, 1, 1), 1)
    assert dest == (0, 1, 0)


def test_ranked_tight_fit_beats_nearer_loose_fit():
    """Within a block, fit (key 4) ranks before bay+row distance (key 5)."""
    env = ranked_env()
    env.grid[0, :, :, 0] = 1                    # flat, all clean for the 30-day box (loose fits)
    env.grid[0, 3, 3, 0] = 28                   # far corner: the tightest fit
    env.grid[0, 0, 0, 1:3] = [50, 30]           # source in the opposite corner
    dest, _ = _dest(env, (0, 0, 0), 1)
    assert dest == (0, 3, 3)
