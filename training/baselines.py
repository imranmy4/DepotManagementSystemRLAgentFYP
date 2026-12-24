"""Heuristic baseline policies for the depot env.

Each policy maps the *unwrapped* env state to a single valid action index,
respecting the current action mask. They are greedy heuristics, each optimising
one of the three competing objectives the agent must trade off:

  - random   : uninformed floor — uniform over valid actions
  - fifo     : minimise idle time — retrieve the oldest container
  - nearest  : minimise crane travel — retrieve the container nearest the crane
  - planner  : strong rule-of-thumb baseline balancing all three
  - nodig    : the planner restricted to top containers, so it never reshuffles

FIFO and Nearest share the SAME inbound rule (place on the shortest stack) so
they differ only in their retrieval strategy. That isolates the outbound
tradeoff, which is the part the RL agent is meant to learn.
"""
import numpy as np

from depot.shape import shape_deviation


def _pick_best(valid, keys, rng, maximize):
    """Pick the valid action with the best key; break ties uniformly at random."""
    keys = np.asarray(keys, dtype=float)
    target = keys.max() if maximize else keys.min()
    tied = valid[np.isclose(keys, target)]
    return int(rng.choice(tied))


def _shortest_stack_inbound(env, valid, rng):
    """Shared inbound rule: place on the shortest (lowest) eligible stack."""
    heights = [int((env.grid[bl, ba, r, :] >= 0).sum())
               for _, bl, ba, r in (env.decode_action(a) for a in valid)]
    return _pick_best(valid, heights, rng, maximize=False)


def random_action(env, rng):
    """Uniform random over currently valid (mask-feasible) actions."""
    valid = np.flatnonzero(env.action_masks())
    return int(rng.choice(valid))


def fifo_action(env, rng):
    """First-in-first-out: retrieve the oldest container; place on shortest stack."""
    valid = np.flatnonzero(env.action_masks())
    if env.mode == 1:  # outbound -> oldest (max dwell)
        dwells = [int(env.grid[bl, ba, r, h])
                  for _, bl, ba, r, h in (env.decode_action(a) for a in valid)]
        return _pick_best(valid, dwells, rng, maximize=True)
    return _shortest_stack_inbound(env, valid, rng)


def nearest_action(env, rng):
    """Greedy crane travel: retrieve the nearest container; place on shortest stack."""
    valid = np.flatnonzero(env.action_masks())
    if env.mode == 1:  # outbound -> nearest to crane (min Manhattan)
        dists = [env.crane_dist(env.crane_pos, (bl, ba, r))
                 for _, bl, ba, r, h in (env.decode_action(a) for a in valid)]
        return _pick_best(valid, dists, rng, maximize=False)
    return _shortest_stack_inbound(env, valid, rng)


# ─── Planner: a reasonable human yard-planner's rule of thumb ────────────────

def planner_action(env, rng, dig=True):
    """Strong heuristic baseline — what a sensible yard planner would do.

    Outbound: containers past the release deadline (reward max_age) go out first; otherwise, and
      among overdue ones, retrieve the container with the best immediate reward at the reward's
      own prices: age bonus (dwell + late) + travel penalty + reshuffle penalty of the
      relocations the env's reshuffler would actually make (env.plan_relocations). I.e. prefer
      old containers, dig only when the age gain outweighs the reshuffles, and prefer nearby
      ones. With dig=False only the top container of each stack is considered.
    Inbound: obey the same safety rules the agent is rewarded for — never create a cliff
      (> cliff_tol tiers above a neighbour) or exceed the pyramid cap. Among safe stacks,
      keep fresh containers together (youngest oldest-container first), then (reward w_shape on)
      the stack that brings the block closest to its pyramid target, then the lowest stack, then
      prefer the block centre. If no stack is safe, take the least-bad one.
    """
    valid = np.flatnonzero(env.action_masks())
    decoded = [env.decode_action(a) for a in valid]
    heights = (env.grid >= 0).sum(axis=3)                         # (B, Ba, R)

    if env.mode == 1:
        if not dig:
            top = [h == heights[bl, ba, r] - 1 for _, bl, ba, r, h in decoded]
            valid, decoded = valid[top], [d for d, is_top in zip(decoded, top) if is_top]
        rc = env.reward_calc
        ages = np.array([int(env.grid[bl, ba, r, h]) for _, bl, ba, r, h in decoded])
        overdue = ages > rc.config.max_age
        n_resh = np.array([int(heights[bl, ba, r]) - 1 - h for _, bl, ba, r, h in decoded])
        # Optimistic score: every relocation at the cheapest scope multiplier. The true score
        # prices the relocations the env's reshuffler would actually make (env.plan_relocations),
        # so it is never higher; only candidates whose optimistic score can still win are planned.
        cheapest = rc.config.w_reshuffle * min(rc.config.reshuffle_mult_same,
                                               rc.config.reshuffle_mult_adjacent,
                                               rc.config.reshuffle_mult_far)
        base = np.array([rc.release_bonus(age) + rc.travel_penalty(env.crane_dist(env.crane_pos,
                                                                                  (bl, ba, r)))
                         for (_, bl, ba, r, h), age in zip(decoded, ages)])
        optimistic = base - cheapest * n_resh
        if overdue.any():                      # past the release deadline: these go out first
            optimistic = np.where(overdue, optimistic, -np.inf)
        true = np.full(len(valid), -np.inf)
        best = -np.inf
        for i in np.argsort(-optimistic, kind="stable"):
            if np.isneginf(optimistic[i]) or (optimistic[i] < best
                                              and not np.isclose(optimistic[i], best)):
                break                          # sorted: no later candidate can win
            if n_resh[i] == 0:
                true[i] = optimistic[i]
            else:
                _, bl, ba, r, h = decoded[i]
                moves = env.plan_relocations(bl, ba, r, h)
                true[i] = base[i] + rc.reshuffle_penalty([m[0] for m in moves])
            best = max(best, true[i])
        return _pick_best(valid, true, rng, maximize=True)

    tol = env.reward_calc.config.cliff_tol
    caps = env.stack_caps                  # pyramid: cap drops per ring (DepotConfig.profile_step)
    center_depth = env.centre_depth
    stack_max = env.grid.max(axis=3)                              # -1 for empty stacks
    shaped = env.reward_calc.config.w_shape > 0
    keys = []
    for _, bl, ba, r in decoded:
        new_h = int(heights[bl, ba, r]) + 1
        excess = 0
        for nba, nr in ((ba - 1, r), (ba + 1, r), (ba, r - 1), (ba, r + 1)):
            if 0 <= nba < env.Ba and 0 <= nr < env.R:
                excess += max(0, new_h - int(heights[bl, nba, nr]) - tol)
        unsafe = excess + max(0, new_h - int(caps[ba, r]))
        # With the pyramid reward on: the placement that leaves the block closest to the target.
        shape = 0.0
        if shaped:
            block = heights[bl:bl + 1].copy()
            before = shape_deviation(block, env.shape_targets, env.shape_floor)[0]
            block[0, ba, r] += 1
            shape = round(shape_deviation(block, env.shape_targets, env.shape_floor)[0] - before, 6)
        keys.append((unsafe, int(stack_max[bl, ba, r]), shape, new_h, -float(center_depth[ba, r])))
    best = min(keys)
    tied = valid[[k == best for k in keys]]
    return int(rng.choice(tied))


def nodig_action(env, rng):
    """The Planner without digging: shows how much of the agent's result "never reshuffle" explains."""
    return planner_action(env, rng, dig=False)
