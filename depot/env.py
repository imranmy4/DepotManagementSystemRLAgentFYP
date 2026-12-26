import numpy as np
import gymnasium as gym
from gymnasium import spaces
from dataclasses import dataclass

from depot.reward import RewardConfig, RewardCalculator
from depot.reshuffle import RESHUFFLERS
from depot.shape import centre_depth, profile_caps, pyramid_targets

@dataclass
class DepotConfig:
    n_blocks: int = 6
    # Blocks are laid out row-major on a block_rows × (n_blocks // block_rows) grid,
    # e.g. 6 blocks, 2 rows -> 0 1 2 / 3 4 5. block_rows = 1 is the old 1D line layout.
    block_rows: int = 2
    n_bays:   int = 4
    n_rows:   int = 4
    n_tiers:  int = 6
    n_ticks:  int = 30   # episode length in ticks (1 tick = 1 day)
    # n_ticks_max > n_ticks -> each episode's length is drawn uniformly in [n_ticks, n_ticks_max]
    # (a window into a continuing yard: the episode end is a cut-off, see step). Else fixed.
    n_ticks_max: int = 0
    max_in:   int = 5    # inbound containers per tick, drawn uniformly from 0..max_in
    max_out:  int = 5    # outbound orders per tick, drawn uniformly from 0..max_out
    # Fraction of yard capacity (0.0–1.0) to pre-fill at reset, spread flat across stacks.
    # Snapshotted in config_used.ini, so a plain evaluation uses the training regime
    # (--stress replaces it with its own fill/age grid). 0.0 = start empty.
    warmstart: float = 0.0
    # Per-episode variety (domain randomisation; all off by default = fixed conditions):
    # warmstart_max > warmstart -> each episode's fill is drawn uniformly in that range.
    warmstart_max: float = 0.0
    # Probability an episode's warmstart uses random ages in [0, n_ticks) per slot (a messy,
    # mixed-age yard) instead of all dwell 0 (uniform, already age-sorted). 1.0 = always.
    warmstart_aged: float = 0.0
    # Each episode shifts max_in and max_out independently by U{-j..j} (min 1), so the
    # agent sees inbound-heavy and outbound-heavy periods.
    demand_jitter: int = 0
    # Mean-reverting demand (a continuing yard hovers around a typical occupancy instead of
    # drifting to full or empty): each episode draws a target fill in
    # [demand_target_fill, demand_target_fill_max] (fixed if max <= min); every tick the inbound
    # cap is scaled by 1 + demand_pull * (target - fill) and the outbound cap by
    # 1 - demand_pull * (target - fill), clipped to [0, 2]. demand_target_fill 0 = off.
    demand_target_fill: float = 0.0
    demand_target_fill_max: float = 0.0
    demand_pull: float = 2.0
    # Warmstart ages in non-"aged" episodes: long-tailed (exponential with this mean, capped at
    # warmstart_age_max) and sorted per stack oldest at the bottom, as stacks build up over time.
    # 0 = all ages 0.
    warmstart_age_mean: float = 0.0
    warmstart_age_max: int = 90
    # warmstart_age_mean_max > warmstart_age_mean -> each episode's age mean is drawn uniformly
    # in that range (young to old yards).
    warmstart_age_mean_max: float = 0.0
    # Past relocations: each episode draws a share in [0, warmstart_inverted_max] of the sorted
    # warmstart stacks (2+ containers) that get one adjacent pair swapped, so an older container
    # sits directly above a younger one. 0 = fully sorted stacks.
    warmstart_inverted_max: float = 0.0
    # Stack-shape preference (pyramid > flat > outer-ring-heavy > towers): a stack's height cap is
    # n_tiers in the block's innermost ring and drops this many tiers per ring towards the edge
    # (depot.shape.profile_caps). The same step shapes the pyramid target of reward w_shape
    # (depot.shape.pyramid_targets). 0 = no cap, flat target.
    profile_step: int = 1
    # Where blocking containers are moved on a retrieval: "minmax" (Caserta et al. 2009, the
    # original) or "ranked" (MinMax extended with distance and stack shape; depot.reshuffle).
    reshuffler: str = "minmax"


class DepotEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: DepotConfig = None, reward_config: RewardConfig = None):
        super().__init__()
        self.config = config or DepotConfig()
        c = self.config

        # Shorthand
        self.B, self.Ba, self.R, self.H = c.n_blocks, c.n_bays, c.n_rows, c.n_tiers
        assert c.block_rows >= 1 and self.B % c.block_rows == 0, \
            f"n_blocks={self.B} not divisible by block_rows={c.block_rows}"
        self.block_cols = self.B // c.block_rows
        # Per-stack shape geometry of one block (same for every block): pyramid height caps and
        # closeness to the block centre (0 edge .. 1 innermost ring).
        self.stack_caps = profile_caps(self.Ba, self.R, self.H, c.profile_step)
        self.centre_depth = centre_depth(self.Ba, self.R)
        # Pyramid target heights per box count of a block, and their unavoidable deviation
        # (reward w_shape and the shape metrics).
        self.shape_targets, self.shape_floor = pyramid_targets(self.Ba, self.R, self.H,
                                                               c.profile_step)

        # Action space sizes
        self.n_inbound  = self.B * self.Ba * self.R
        self.n_outbound = self.B * self.Ba * self.R * self.H
        self.n_actions  = self.n_inbound + self.n_outbound

        # Observation feature count. Two per-tier channels (occupancy + dwell) keep full
        # grid information without a -1 sentinel; four per-stack summaries (height,
        # top_dwell, max_dwell, dist_to_cr) expose the decision-relevant order statistics
        # directly so the policy needn't recompute them from the raw grid. See _get_obs.
        grid_size    = self.B * self.Ba * self.R * self.H   # per channel
        stack_size   = self.B * self.Ba * self.R            # per per-stack feature
        n_grid_ch    = 2   # occupancy, dwell
        n_stack_feat = 4   # height, top_dwell, max_dwell, dist_to_cr
        max_d_size   = self.B
        scalar_size  = 7   # mode, crane_pos(3), occ, mean_d, std_d (no tick: see step)
        self.obs_size = (n_grid_ch * grid_size
                         + n_stack_feat * stack_size
                         + max_d_size + scalar_size)

        # Gymnasium spaces. Every feature is >= 0 (empty slots encode as 0 in the
        # dwell channel and are flagged by the occupancy channel), so low=0.
        self.action_space = spaces.Discrete(self.n_actions)
        self.observation_space = spaces.Box(
            low=0.0,
            high=np.inf,
            shape=(self.obs_size,),
            dtype=np.float32,
        )

        # Internal env state (initialised properly in reset)
        self.grid = None
        self.mode = 0
        # Day counter: ends the episode at ep_n_ticks and bounds quiet-day skipping; not observed.
        self.tick = 0
        # Per-episode conditions (redrawn in reset by _draw_episode_conditions).
        self.ep_n_ticks = c.n_ticks
        self.ep_target_fill = 0.0
        self.n_in_remaining  = 0
        self.n_out_remaining = 0
        self.crane_pos = np.array([0, 0, 0], dtype=np.int32)

        self.reward_calc = RewardCalculator(reward_config or RewardConfig(), self)
        assert c.reshuffler in RESHUFFLERS, \
            f"reshuffler={c.reshuffler!r}, choose one of {sorted(RESHUFFLERS)}"
        self.reshuffler  = RESHUFFLERS[c.reshuffler](self)
        self._tick_penalty = 0.0   # idle + overdue penalty of the ticks ended this step

    def _get_obs(self) -> np.ndarray:
        """Flat observation vector, in this order (empty slots/stacks/blocks read 0, never -1):

        Grid channels (B, Ba, R, H):
        - occupancy: 1 if the slot is occupied, 0 if empty
        - dwell: age of the container in the slot (0 when empty; occupancy tells them apart)
        Per-stack summaries (B, Ba, R):
        - height: number of occupied tiers
        - top_dwell: age of the topmost container
        - max_dwell: age of the oldest container
        - dist_to_cr: crane distance from the stack to the crane's current position
        Scalars (7): mode (0 inbound / 1 outbound), crane position (bl, ba, r),
        occupancy ratio, mean and std of the ages in the yard
        Per block (B): age of the oldest container in the block
        """
        occupied_mask = self.grid >= 0                       # (B, Ba, R, H)
        occupancy = occupied_mask.astype(np.float32)         # 1 occupied / 0 empty
        dwell_ch = np.where(occupied_mask, self.grid, 0).astype(np.float32)

        heights = occupied_mask.sum(axis=3)                  # (B, Ba, R)

        # Topmost container's dwell: the 0-reshuffle retrieval option; 0 for empty stacks.
        top_idx = np.clip(heights - 1, 0, self.H - 1)
        top_dwell = np.take_along_axis(self.grid, top_idx[..., None], axis=3)[..., 0]
        top_dwell = np.where(heights > 0, top_dwell, 0).astype(np.float32)

        # Oldest container anywhere in the stack; 0 for empty stacks (their raw max is -1).
        stack_max = self.grid.max(axis=3)
        max_dwell = np.where(stack_max >= 0, stack_max, 0).astype(np.float32)

        # Per-stack Manhattan distance from current crane position
        bl_idx = np.arange(self.B).reshape(self.B, 1, 1)
        ba_idx = np.arange(self.Ba).reshape(1, self.Ba, 1)
        r_idx  = np.arange(self.R).reshape(1, 1, self.R)
        dist_to_cr = (
            self.block_dist(bl_idx, self.crane_pos[0])
            + np.abs(ba_idx - self.crane_pos[1])
            + np.abs(r_idx - self.crane_pos[2])
        ).astype(np.float32)  # (B, Ba, R)

        occ_ratio = occupied_mask.sum() / self.grid.size

        # Yard-wide dwell stats over occupied slots (0 when yard empty)
        occupied_dwell = self.grid[occupied_mask]
        if occupied_dwell.size > 0:
            mean_d = float(occupied_dwell.mean())
            std_d = float(occupied_dwell.std())
        else:
            mean_d = 0.0
            std_d = 0.0

        # Per-block max dwell: 0 for an empty block (no -1 sentinel in the observation)
        block_max = self.grid.reshape(self.B, -1).max(axis=1)
        max_d = np.where(block_max >= 0, block_max, 0).astype(np.float32)

        obs = np.concatenate([
            occupancy.flatten(),
            dwell_ch.flatten(),
            heights.astype(np.float32).flatten(),
            top_dwell.flatten(),
            max_dwell.flatten(),
            dist_to_cr.flatten(),
            [float(self.mode)],
            self.crane_pos.astype(np.float32),
            [occ_ratio],
            [mean_d],
            [std_d],
            max_d,
        ]).astype(np.float32)

        return obs

    def action_masks(self) -> np.ndarray:
        """
        Build boolean mask of length n_actions.
        Inbound mode  → only inbound indices valid (and only stacks with free tiers)
        Outbound mode → only outbound indices valid: occupied slots whose containers above
                        fit in the free tiers outside their stack
        """
        mask = np.zeros(self.n_actions, dtype=bool)

        if self.mode == 0:  # inbound
            # stack has free tier if any tier in the stack is -1
            occupied_per_stack = (self.grid >= 0).sum(axis=3)  # (B, Ba, R)
            valid_stacks = occupied_per_stack < self.H
            mask[:self.n_inbound] = valid_stacks.flatten()
        else:  # outbound
            # A buried slot is retrievable only if the containers above it can
            # actually be relocated: it needs (height-1-h) free tiers OUTSIDE its
            # own stack (the reshuffler can't use the source stack). Top containers
            # need 0 reshuffles, so they are always retrievable.
            heights = (self.grid >= 0).sum(axis=3)             # (B, Ba, R)
            total_free = self.grid.size - int((self.grid >= 0).sum())
            free_outside = total_free - (self.H - heights)     # (B, Ba, R)
            h_idx = np.arange(self.H).reshape(1, 1, 1, self.H)
            n_reshuffles = heights[..., None] - 1 - h_idx      # (B, Ba, R, H)
            feasible = (self.grid >= 0) & (free_outside[..., None] >= n_reshuffles)
            mask[self.n_inbound:] = feasible.flatten()

        return mask

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.grid = np.full(
            (self.B, self.Ba, self.R, self.H),
            -1,
            dtype=np.int32,
        )
        self.tick = 0
        self.crane_pos = np.array([0, 0, 0], dtype=np.int32)

        self._draw_episode_conditions()
        self._warmstart_yard()  # optionally pre-fill the yard (episode warmstart)

        # Draw the first actionable tick's demand, skipping ticks with nothing to do
        while self.tick < self.ep_n_ticks:
            self._draw_new_tick_demand()
            if self._resolve_mode():
                break
            self._end_tick()
        self._tick_penalty = 0.0      # ticks skipped before the first step carry no reward

        return self._get_obs(), {}

    def _draw_episode_conditions(self):
        """Per-episode demand caps, warmstart fill and age mode. Draws from np_random only
        when randomisation is enabled, so fixed-condition seeds reproduce exactly."""
        c, rng = self.config, self.np_random
        self.ep_max_in, self.ep_max_out = c.max_in, c.max_out
        if c.demand_jitter > 0:
            j = c.demand_jitter
            self.ep_max_in = max(1, c.max_in + int(rng.integers(-j, j + 1)))
            self.ep_max_out = max(1, c.max_out + int(rng.integers(-j, j + 1)))
        self.ep_warmstart = float(c.warmstart)
        if c.warmstart_max > c.warmstart:
            self.ep_warmstart = float(rng.uniform(c.warmstart, c.warmstart_max))
        p = float(c.warmstart_aged)
        self.ep_warmstart_aged = p >= 1.0 or (p > 0.0 and bool(rng.random() < p))
        self.ep_age_mean = float(c.warmstart_age_mean)
        if c.warmstart_age_mean_max > c.warmstart_age_mean:
            self.ep_age_mean = float(rng.uniform(c.warmstart_age_mean, c.warmstart_age_mean_max))
        self.ep_inverted = 0.0
        if c.warmstart_inverted_max > 0:
            self.ep_inverted = float(rng.uniform(0.0, c.warmstart_inverted_max))
        self.ep_n_ticks = c.n_ticks
        if c.n_ticks_max > c.n_ticks:
            self.ep_n_ticks = int(rng.integers(c.n_ticks, c.n_ticks_max + 1))
        self.ep_target_fill = float(c.demand_target_fill)
        if c.demand_target_fill > 0 and c.demand_target_fill_max > c.demand_target_fill:
            self.ep_target_fill = float(rng.uniform(c.demand_target_fill, c.demand_target_fill_max))

    def _warmstart_yard(self):
        """Pre-fill the yard flat to this episode's warmstart fraction (0.0–1.0).

        "Flat" = containers spread as evenly as possible across stacks (heights differ by
        at most 1, the remainder placed on a random subset of stacks), filling bottom-up.
        Ages: random in [0, n_ticks) per slot when this episode is "aged" (see
        _draw_episode_conditions); otherwise long-tailed and sorted oldest-at-the-bottom when
        warmstart_age_mean > 0, else all 0. Sorted stacks then get this episode's share of
        inverted pairs (see _invert_pairs). Uses self.np_random, so a given reset seed
        reproduces the same warmstart for every policy (paired-fair in evaluation).
        """
        frac = min(1.0, max(0.0, self.ep_warmstart))
        if frac <= 0.0:
            return
        capacity = self.grid.size
        n_fill = min(capacity, int(round(frac * capacity)))
        n_stacks = self.B * self.Ba * self.R

        base, extra = divmod(n_fill, n_stacks)
        heights = np.full(n_stacks, base, dtype=np.int32)
        if extra:
            heights[self.np_random.permutation(n_stacks)[:extra]] += 1
        heights = heights.reshape(self.B, self.Ba, self.R)

        tier = np.arange(self.H).reshape(1, 1, 1, self.H)
        occupied = tier < heights[..., None]                       # (B, Ba, R, H)
        c = self.config
        if self.ep_warmstart_aged:
            ages = self.np_random.integers(0, max(1, c.n_ticks), size=self.grid.shape)
        elif c.warmstart_age_mean > 0:
            ages = np.minimum(self.np_random.exponential(self.ep_age_mean, size=self.grid.shape),
                              c.warmstart_age_max).astype(np.int32)
        else:
            ages = np.zeros(self.grid.shape, dtype=np.int32)
        grid = np.where(occupied, ages, -1).astype(np.int32)
        if not self.ep_warmstart_aged and c.warmstart_age_mean > 0:
            grid = -np.sort(-grid, axis=3)      # descending per stack: oldest at the bottom
            self._invert_pairs(grid)
        self.grid = grid

    def _invert_pairs(self, grid):
        """Swap one random adjacent pair in this episode's share of the stacks with 2+ containers
        (in place), as past relocations would: an older container ends up above a younger one."""
        if self.ep_inverted <= 0.0:
            return
        heights = (grid >= 0).sum(axis=3)
        stacks = np.argwhere(heights >= 2)
        n = int(round(self.ep_inverted * len(stacks)))
        if n == 0:
            return
        for bl, ba, r in stacks[self.np_random.permutation(len(stacks))[:n]]:
            h = int(self.np_random.integers(0, heights[bl, ba, r] - 1))
            grid[bl, ba, r, [h, h + 1]] = grid[bl, ba, r, [h + 1, h]]

    def step(self, action: int):
        decoded = self.decode_action(action)
        self._tick_penalty = 0.0

        if decoded[0] == "inbound":
            _, bl, ba, r = decoded
            self._apply_inbound(bl, ba, r)
            reward, breakdown = self.reward_calc.compute_inbound_step(bl, ba, r)
        else:
            _, bl, ba, r, h = decoded
            # Read the retrieved dwell BEFORE removal (the slot becomes -1 after)
            retrieved_dwell = int(self.grid[bl, ba, r, h])
            dist, reshuffle_dists, _ = self._apply_outbound(bl, ba, r, h)
            reward, breakdown = self.reward_calc.compute_outbound_step(
                retrieved_dwell, dist, reshuffle_dists)

        self._update_mode_or_advance()

        # Tick penalty (idle + overdue) of every tick that ended during this step
        if self._tick_penalty:
            reward += self._tick_penalty
            breakdown["tick_penalty"] = self._tick_penalty

        # The episode length is a training cut-off, not the end of the depot: truncated (not
        # terminated) lets PPO bootstrap the value of the final state instead of treating it as 0.
        terminated = False
        truncated = self.tick >= self.ep_n_ticks

        info = {"reward_breakdown": breakdown}

        return self._get_obs(), float(reward), terminated, truncated, info
    
    def render(self):
        pass

    def close(self):
        pass


    # ─── Action encoding ────────────────────────────────────────────

    def encode_inbound(self, bl: int, ba: int, r: int) -> int:
        """(bl, ba, r) → flat action index in [0, n_inbound)."""
        return bl * (self.Ba * self.R) + ba * self.R + r

    def encode_outbound(self, bl: int, ba: int, r: int, h: int) -> int:
        """(bl, ba, r, h) → flat action index in [n_inbound, n_actions)."""
        return (self.n_inbound
                + bl * (self.Ba * self.R * self.H)
                + ba * (self.R * self.H)
                + r  * self.H
                + h)

    def decode_action(self, action: int):
        """
        Flat action index → tuple describing the action.
        Returns:
            ("inbound",  bl, ba, r)       if inbound
            ("outbound", bl, ba, r, h)    if outbound
        """
        if action < self.n_inbound:
            bl = action // (self.Ba * self.R)
            rem = action % (self.Ba * self.R)
            ba = rem // self.R
            r  = rem % self.R
            return ("inbound", bl, ba, r)
        else:
            local = action - self.n_inbound
            bl = local // (self.Ba * self.R * self.H)
            rem = local % (self.Ba * self.R * self.H)
            ba = rem // (self.R * self.H)
            rem = rem % (self.R * self.H)
            r  = rem // self.H
            h  = rem % self.H
            return ("outbound", bl, ba, r, h)
    
    # ─── Utilities ──────────────────────────────────────────────────

    def block_coords(self, bl):
        """(row, col) of block `bl` on the block grid (row-major numbering)."""
        return bl // self.block_cols, bl % self.block_cols

    def block_dist(self, a, b):
        """Manhattan distance between blocks a and b on the block grid.
        Works elementwise on numpy arrays. Reduces to |a - b| when block_rows = 1."""
        (ar, ac), (br, bc) = self.block_coords(a), self.block_coords(b)
        return np.abs(ar - br) + np.abs(ac - bc)

    def crane_dist(self, p, q) -> int:
        """Crane Manhattan distance between positions (bl, ba, r): block-grid
        distance plus in-block bay and row distance."""
        return int(self.block_dist(int(p[0]), int(q[0]))
                   + abs(int(p[1]) - int(q[1])) + abs(int(p[2]) - int(q[2])))

    def _stack_height(self, bl: int, ba: int, r: int) -> int:
        """Number of occupied tiers in a stack."""
        return int((self.grid[bl, ba, r, :] >= 0).sum())

    def _yard_occupancy(self) -> int:
        """Total occupied slots across the yard."""
        return int((self.grid >= 0).sum())

    def _yard_full(self) -> bool:
        """True when every slot in the yard is occupied."""
        return self._yard_occupancy() >= self.grid.size

    def _draw_new_tick_demand(self):
        """Sample inbound/outbound counts for a new tick: uniform in [0, cap], the caps leaning
        towards the episode's target fill when mean-reverting demand is on."""
        cap_in, cap_out = self.ep_max_in, self.ep_max_out
        if self.ep_target_fill > 0:
            fill = self._yard_occupancy() / self.grid.size
            lean = self.config.demand_pull * (self.ep_target_fill - fill)
            cap_in = int(round(cap_in * float(np.clip(1 + lean, 0.0, 2.0))))
            cap_out = int(round(cap_out * float(np.clip(1 - lean, 0.0, 2.0))))
        self.n_in_remaining  = int(self.np_random.integers(0, cap_in + 1))
        self.n_out_remaining = int(self.np_random.integers(0, cap_out + 1))

    def _resolve_mode(self) -> bool:
        """
        Drop demand the current yard can't serve, then pick the starting mode
        for the tick. Returns False when nothing is actionable (caller skips
        the tick).

        - outbound demand is impossible from an empty yard  -> dropped
        - inbound demand is impossible into a full yard      -> dropped
        - outbound first when the yard can cover it, or when no inbound demand remains;
          otherwise inbound
        """
        if self.n_out_remaining > 0 and self._yard_occupancy() == 0:
            self.n_out_remaining = 0
        if self.n_in_remaining > 0 and self._yard_full():
            self.n_in_remaining = 0

        if self.n_in_remaining == 0 and self.n_out_remaining == 0:
            return False

        if self.n_out_remaining > 0 and (
            self._yard_occupancy() >= self.n_out_remaining or self.n_in_remaining == 0
        ):
            self.mode = 1  # outbound
        else:
            self.mode = 0  # inbound
        return True

    # ─── Transitions ────────────────────────────────────────────────

    def _apply_inbound(self, bl: int, ba: int, r: int):
        """Place a container at the next free tier of (bl, ba, r)."""
        h = self._stack_height(bl, ba, r)
        assert h < self.H, f"Stack ({bl},{ba},{r}) is full"
        self.grid[bl, ba, r, h] = 0  # dwell starts at 0
        self.n_in_remaining -= 1

    def _apply_outbound(self, bl: int, ba: int, r: int, h: int):
        """
        Retrieve container at (bl, ba, r, h).
        Relocates containers above target via MinMax.
        Returns (crane Manhattan distance, per-relocation block distances, relocation moves
        as returned by Reshuffler.relocate_above).
        """
        assert self.grid[bl, ba, r, h] >= 0, f"Slot ({bl},{ba},{r},{h}) is empty"

        # Crane travel BEFORE reshuffle moves
        prev_pos = self.crane_pos.copy()
        new_pos = np.array([bl, ba, r], dtype=np.int32)
        dist = self.crane_dist(prev_pos, new_pos)
        self.crane_pos = new_pos

        # Relocate containers above the target
        reshuffle_moves = self.reshuffler.relocate_above(bl, ba, r, h)
        reshuffle_dists = [m[0] for m in reshuffle_moves]

        # Remove the target container
        self.grid[bl, ba, r, h] = -1

        self.n_out_remaining -= 1
        return dist, reshuffle_dists, reshuffle_moves

    def plan_relocations(self, bl: int, ba: int, r: int, h: int) -> list:
        """Relocations the reshuffler would make to retrieve (bl, ba, r, h), without changing
        the grid. Same move tuples as Reshuffler.relocate_above."""
        saved = self.grid
        self.grid = saved.copy()
        try:
            return self.reshuffler.relocate_above(bl, ba, r, h)
        finally:
            self.grid = saved

    def _end_tick(self):
        """Age containers by one tick, advance the tick and add its idle + overdue penalty."""
        self.grid[self.grid >= 0] += 1
        self.tick += 1
        self._tick_penalty += self.reward_calc.tick_penalty()

    def _advance_tick(self):
        """End the current tick, then skip ticks with nothing actionable (empty draws, or
        demand the yard can't serve) until one has demand or the episode ends."""
        self._end_tick()
        while self.tick < self.ep_n_ticks:
            self._draw_new_tick_demand()
            if self._resolve_mode():
                return
            self._end_tick()

    def _update_mode_or_advance(self):
        """
        After an action, keep draining the current mode while it has demand AND
        remains feasible; otherwise drop unservable demand, then switch mode or
        advance the tick.
        """
        if self.mode == 0:  # finished an inbound
            if self.n_in_remaining > 0 and not self._yard_full():
                return  # keep placing
            self.n_in_remaining = 0  # drop inbound that no longer fits (yard full)
            if self.n_out_remaining > 0 and self._yard_occupancy() > 0:
                self.mode = 1
            else:
                self.n_out_remaining = 0
                self._advance_tick()
        else:  # finished an outbound
            if self.n_out_remaining > 0 and self._yard_occupancy() > 0:
                return  # keep retrieving
            self.n_out_remaining = 0  # drop outbound demand the empty yard can't serve
            if self.n_in_remaining > 0 and not self._yard_full():
                self.mode = 0
            else:
                self.n_in_remaining = 0
                self._advance_tick()