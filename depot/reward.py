"""Reward terms of the depot env: burial, cliff (towers) and centre bonus on inbound; dwell and late (bonuses),
travel and reshuffle on outbound; mean idle, overdue and pyramid shape per tick. Retrieval is
priced by the ranked operational terms and, through the per-tick shape term, by the shape a
release leaves behind.

Weights follow the collaborator's ranking reshuffle > crane travel > dwell time for normal boxes:
the full range of each less important term fits under one unit of the next (current 6-block yard:
travel 0.3 x max distance 9 = 2.7 < one reshuffle 3; age 0.3 x log(1 + 365) = 1.8 < 2.7). Age
enters as log(1 + days), so relative age counts: doubling a box's age adds about the same bonus
whether it is 10 or 100 days old. Old boxes overtake that ranking on purpose (user, 2026-12-06):
from late_onset_frac x max_age the late bonus rises linearly to w_late (one reshuffle) at the
deadline, and past it the per-tick overdue charge takes over.
"""
from dataclasses import dataclass

import numpy as np

from depot.shape import shape_deviation


@dataclass
class RewardConfig:
    # Inbound: penalty for burying containers, scaled by the oldest one below the new container
    # (capped: burying costs about one future reshuffle regardless of age; uncapped it swamps
    # the other terms in a mature yard). An empty stack costs nothing.
    w_burial:            float = 2.0
    burial_cap:          float = 5.0    # cap (days) on the age used by w_burial

    # Outbound
    w_dwell:             float = 0.3    # bonus per unit of log(1 + age) of the retrieved container
    w_travel:            float = 0.3    # per unit of crane distance
    w_reshuffle:         float = 3.0    # penalty per relocated container, x its multiplier below
    # Reshuffle scope multipliers (cost grows the farther a container is moved).
    reshuffle_mult_same:     float = 1.0  # destination in the source block
    reshuffle_mult_adjacent: float = 2.0  # destination one block away
    reshuffle_mult_far:      float = 3.0  # destination >= 2 blocks away

    # Stack shape (inbound): penalise a stack standing more than cliff_tol tiers above its in-block
    # neighbours (a tower), as the MEAN excess over the neighbours so centre, edge and corner
    # stacks pay the same for the same steepness.
    w_cliff:             float = 15.0
    cliff_tol:           int   = 1
    # Pyramid shape (per tick): tiers by which the stacks miss the pyramid target for each
    # block's box count (depot.shape.pyramid_targets, ring step = DepotConfig.profile_step),
    # summed over the yard. Counts placements, releases and relocations alike. 0 = off.
    w_shape:             float = 0.0
    # Centre bonus (inbound): w_center x closeness of the placed stack to the block centre
    # (depot.shape.centre_depth: 0 on the edge, 1 in the innermost ring). 0 = off.
    w_center:            float = 0.0

    # Per tick: mean log(1 + age) of the containers in the yard.
    w_mean_idle:         float = 0.2
    # Release deadline: each container older than max_age days costs w_overdue per tick, so a few
    # overdue days outweigh a reshuffle and overdue containers are worth digging out.
    max_age:             float = 150.0
    w_overdue:           float = 1.0
    # Lateness scaling of the overdue charge: a box overdue_scale days past the deadline costs one
    # more w_overdue per tick, so the latest box is the most urgent. 0 = flat charge per box.
    overdue_scale:       float = 0.0
    # Late bonus on release: 0 below late_onset_frac x max_age, rising linearly to w_late at
    # max_age (and staying there), so an old box outranks travel and then a reshuffle before it
    # is overdue. Relative to max_age, so it scales with the deadline. 0 = off (old snapshots).
    w_late:              float = 0.0
    late_onset_frac:     float = 0.6


# Fields of earlier reward versions, still present in old run snapshots; ignored when loading.
LEGACY_REWARD_FIELDS = frozenset({
    "w_action_bonus", "w_height", "w_travel_compensate", "threshold_divisor", "w_profile",
    "profile_step", "w_max_idle", "w_episode_bonus", "w_full_drop",
})


class RewardCalculator:
    """Computes reward components; returns the total and a per-term breakdown."""

    def __init__(self, config: RewardConfig, env):
        self.config = config
        self.env = env

    # ─── Inbound ─────────────────────────────────────────────────────

    def burial_penalty(self, bl: int, ba: int, r: int) -> float:
        """Penalty for the container just placed on (bl, ba, r), scaled by the oldest container
        below it; 0 on an empty stack. Evaluated on the post-placement grid."""
        stack = self.env.grid[bl, ba, r, :]
        below = stack[stack >= 0][:-1]          # stacks fill bottom-up: the new one is on top
        if len(below) == 0:
            return 0.0
        oldest = min(float(below.max()), self.config.burial_cap)
        return -self.config.w_burial * (oldest + 1)   # +1: burying fresh containers still costs

    # ─── Shape (post-action grid) ────────────────────────────────────

    def cliff_penalty(self, bl: int, ba: int, r: int) -> float:
        """Penalty for stack (bl, ba, r) standing more than cliff_tol tiers above its in-block
        neighbours (a tower), averaged over the neighbours."""
        if self.config.w_cliff == 0:
            return 0.0
        h = (self.env.grid[bl] >= 0).sum(axis=2)            # (Ba, R) heights in this block
        hs = int(h[ba, r])
        excess, n_nb = 0, 0
        for nba, nr in ((ba - 1, r), (ba + 1, r), (ba, r - 1), (ba, r + 1)):
            if 0 <= nba < self.env.Ba and 0 <= nr < self.env.R:
                excess += max(0, hs - int(h[nba, nr]) - self.config.cliff_tol)
                n_nb += 1
        return -self.config.w_cliff * excess / n_nb if n_nb else 0.0

    def center_bonus(self, ba: int, r: int) -> float:
        """Bonus for placing on stack (ba, r): w_center x its closeness to the block centre."""
        return self.config.w_center * float(self.env.centre_depth[ba, r])

    # ─── Outbound ────────────────────────────────────────────────────

    def dwell_reward(self, dwell: float) -> float:
        """Reward for releasing an old container: w·log(1 + dwell), read before removal."""
        return self.config.w_dwell * float(np.log1p(max(0.0, float(dwell))))

    def late_bonus(self, dwell: float) -> float:
        """Reward for releasing a container near its deadline: w_late · ramp from the onset age
        (late_onset_frac · max_age) to max_age, clamped to [0, 1]; read before removal."""
        if self.config.w_late == 0:
            return 0.0
        onset = self.config.late_onset_frac * self.config.max_age
        span = max(self.config.max_age - onset, 1e-9)
        return self.config.w_late * float(np.clip((float(dwell) - onset) / span, 0.0, 1.0))

    def release_bonus(self, dwell: float) -> float:
        """Everything a release earns for the container's age: dwell + late bonus."""
        return self.dwell_reward(dwell) + self.late_bonus(dwell)

    def travel_penalty(self, dist: float) -> float:
        return -self.config.w_travel * dist

    def reshuffle_penalty(self, block_dists) -> float:
        """Penalty per relocated container, scaled by its block distance (same / adjacent / far)."""
        mult = (self.config.reshuffle_mult_same, self.config.reshuffle_mult_adjacent,
                self.config.reshuffle_mult_far)
        return -self.config.w_reshuffle * sum(mult[min(int(d), 2)] for d in block_dists)

    # ─── Per tick ────────────────────────────────────────────────────

    def shape_penalty(self) -> float:
        """Penalty for the yard's distance from the pyramid shape: w_shape x tiers off target."""
        if self.config.w_shape == 0:
            return 0.0
        heights = (self.env.grid >= 0).sum(axis=3)
        dev = shape_deviation(heights, self.env.shape_targets, self.env.shape_floor)
        return -self.config.w_shape * float(dev.sum())

    def tick_penalty(self) -> float:
        """Penalty for one tick: mean log(1 + dwell) of the yard plus a charge per container
        past the release deadline (flat, or rising with lateness when overdue_scale > 0), plus
        the pyramid shape penalty."""
        occupied = self.env.grid[self.env.grid >= 0]
        if len(occupied) == 0:
            return 0.0
        late = occupied[occupied > self.config.max_age] - self.config.max_age
        overdue = float(len(late))
        if self.config.overdue_scale > 0:
            overdue += float(late.sum()) / self.config.overdue_scale
        return self.shape_penalty() - (self.config.w_mean_idle * float(np.log1p(occupied).mean())
                                       + self.config.w_overdue * overdue)

    # ─── Per step ────────────────────────────────────────────────────

    def compute_inbound_step(self, bl, ba, r) -> tuple[float, dict]:
        breakdown = {
            "burial": self.burial_penalty(bl, ba, r),
            "cliff":  self.cliff_penalty(bl, ba, r),
            "center": self.center_bonus(ba, r),
        }
        return sum(breakdown.values()), breakdown

    def compute_outbound_step(self, retrieved_dwell, dist, reshuffle_dists) -> tuple[float, dict]:
        breakdown = {
            "dwell":     self.dwell_reward(retrieved_dwell),
            "late":      self.late_bonus(retrieved_dwell),
            "travel":    self.travel_penalty(dist),
            "reshuffle": self.reshuffle_penalty(reshuffle_dists),
        }
        return sum(breakdown.values()), breakdown
