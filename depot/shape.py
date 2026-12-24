"""Block geometry for the stack-shape preference (pyramid > flat > outer-ring-heavy > towers):
the ring of each stack in a block and the per-ring height caps. Shared by the env, the reward,
the reshuffler and the Planner baseline, so they all use one definition of the pyramid."""
import numpy as np


def block_rings(Ba: int, R: int):
    """(Ba, R) ring index of each stack in a block (0 = outer edge) and the innermost
    ring index: the distance to the nearer end along each axis that has a middle (3+ stacks),
    the smaller of the two. An axis of 1-2 stacks has no middle and is ignored, so long thin
    blocks rise and fall along their length; with no such axis the block is flat (all 0).
    e.g. 4x4 -> outer 12 stacks ring 0, inner 2x2 ring 1; 2x7 -> rows 0 1 2 3 2 1 0;
    7x7 -> rings 0..3; 2x2 -> all 0."""
    ring = np.full((Ba, R), np.iinfo(np.int64).max, dtype=np.int64)
    inner = None
    for n, shape in ((Ba, (Ba, 1)), (R, (1, R))):
        if (n - 1) // 2 == 0:
            continue                                         # no middle along this axis
        i = np.arange(n).reshape(shape)
        ring = np.minimum(ring, np.minimum(i, n - 1 - i))
        inner = (n - 1) // 2 if inner is None else min(inner, (n - 1) // 2)
    if inner is None:
        return np.zeros((Ba, R), dtype=np.int64), 0
    return ring, inner


def profile_caps(Ba: int, R: int, H: int, step: int) -> np.ndarray:
    """(Ba, R) pyramid height caps for one block: H in the innermost ring, dropping
    `step` tiers per ring towards the edge (never below 1). step 0 = no cap (H everywhere).
    e.g. 4x4, H=6, step=1 -> outer 12 stacks cap 5, inner 2x2 cap 6."""
    ring, inner = block_rings(Ba, R)
    return np.maximum(1, H - step * (inner - ring))


def centre_depth(Ba: int, R: int) -> np.ndarray:
    """(Ba, R) closeness to the block centre: 0 on the outer edge, 1 in the innermost ring."""
    ring, inner = block_rings(Ba, R)
    return ring / inner if inner > 0 else np.zeros_like(ring, dtype=float)


def pyramid_targets(Ba: int, R: int, H: int, step: int):
    """Pyramid target heights of one block for every box count, and the smallest deviation
    integer heights can reach.

    Boxes are poured into a pyramid mould: the innermost ring fills first and each ring outward
    stands `step` tiers lower, like water rising over a stepped floor. The targets always add up
    to the box count, so a full block is flat and full (no capacity lost). step 0 = flat target.
    e.g. 4x4, H=6, step=1, 50 boxes -> inner 2x2 3.875, outer 12 stacks 2.875.

    Returns (targets, floor): targets (Ba*R*H + 1, Ba, R) float, indexed by box count; floor
    (Ba*R*H + 1,) the minimum of sum |height - target| over integer heights with that count.
    """
    ring, inner = block_rings(Ba, R)
    offset = (step * (inner - ring)).astype(float)               # tiers below the centre level
    n_max = Ba * R * H
    targets = np.zeros((n_max + 1, Ba, R))
    floor = np.zeros(n_max + 1)
    for n in range(1, n_max + 1):
        lo, hi = 0.0, H + float(offset.max())                    # water level bounds
        for _ in range(60):                                      # bisection on the water level
            mid = 0.5 * (lo + hi)
            if np.clip(mid - offset, 0, H).sum() < n:
                lo = mid
            else:
                hi = mid
        t = np.round(np.clip(hi - offset, 0, H), 9)              # drop bisection noise
        targets[n] = t
        # Best integer heights: round the k stacks with the largest fractions up, the rest down.
        frac = np.sort((t - np.floor(t)).ravel())[::-1]
        k = int(round(frac.sum()))
        floor[n] = (1 - frac[:k]).sum() + frac[k:].sum()
    return targets, floor


def shape_deviation(heights: np.ndarray, targets: np.ndarray, floor: np.ndarray) -> np.ndarray:
    """(B,) per block: tiers by which the stack heights miss the pyramid target for the
    block's box count, above the unavoidable floor. 0 = as close to the pyramid as possible.
    heights (B, Ba, R); targets, floor from pyramid_targets."""
    n = heights.reshape(len(heights), -1).sum(axis=1)
    dev = np.abs(heights - targets[n]).reshape(len(heights), -1).sum(axis=1)
    return np.maximum(0.0, dev - floor[n])


def centre_minus_edge(heights: np.ndarray, Ba: int, R: int, exists=True) -> float:
    """Mean height of the innermost ring minus mean height of the outer edge, over non-empty
    blocks (> 0 = pyramid, 0 = flat, < 0 = outer-ring-heavy). heights (B, Ba, R); exists (B, Ba, R):
    stacks to count."""
    ring, inner = block_rings(Ba, R)
    used = heights.reshape(len(heights), -1).sum(axis=1) > 0
    if inner == 0 or not used.any():
        return 0.0
    count = np.broadcast_to(exists, heights.shape) & used[:, None, None]
    return float(heights[count & (ring == inner)].mean() - heights[count & (ring == 0)].mean())
