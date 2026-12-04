"""Block geometry for the stack-shape preference (pyramid > flat > outer-ring-heavy > towers):
the ring of each stack in a block and the per-ring height caps. Shared by the env, the reward,
the reshuffler and the Planner baseline, so they all use one definition of the pyramid."""
import numpy as np


def block_rings(Ba: int, R: int):
    """(Ba, R) ring index of each stack in a block (0 = outer edge) and the innermost
    ring index. e.g. 4x4 -> outer 12 stacks ring 0, inner 2x2 ring 1."""
    ba = np.arange(Ba).reshape(Ba, 1)
    r = np.arange(R).reshape(1, R)
    ring = np.minimum(np.minimum(ba, Ba - 1 - ba), np.minimum(r, R - 1 - r))
    return ring, (min(Ba, R) - 1) // 2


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
