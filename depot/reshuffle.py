"""Reshufflers: where the containers above a retrieved one are moved. Chosen per run by
DepotConfig.reshuffler ("minmax" | "ranked"); see RESHUFFLERS."""
import numpy as np


class Reshuffler:
    """Shared loop: move the containers above the target, top-down, one destination at a time.
    Subclasses choose each destination (_find_destination), only in blocks of the same box size."""

    def __init__(self, env):
        self.env = env

    # ─── Public API ─────────────────────────────────────────────────

    def relocate_above(self, bl: int, ba: int, r: int, target_h: int) -> list:
        """
        Move all containers above target_h in stack (bl, ba, r) elsewhere.
        Returns a list of tuples (block_dist, src_bl, src_ba, src_r, src_h,
        dest_bl, dest_ba, dest_r, dest_h) — one per relocated container.
        block_dist = Manhattan distance between source and destination blocks on
        the block grid (0 same, 1 adjacent, >=2 farther).
        The number of relocations is simply len(result).
        """
        moves = []
        # Process top-down: move highest tier first
        h = self.env._stack_height(bl, ba, r) - 1
        while h > target_h:
            dwell = int(self.env.grid[bl, ba, r, h])
            dest = self._find_destination(bl, ba, r, dwell)
            dest_h = self.env._stack_height(dest[0], dest[1], dest[2])
            self._move_container(bl, ba, r, h, dest, dwell)
            moves.append((int(self.env.block_dist(bl, dest[0])), bl, ba, r, h,
                          dest[0], dest[1], dest[2], dest_h))
            h -= 1
        return moves

    def _find_destination(self, src_bl, src_ba, src_r, dwell):
        """(bl, ba, r) of the stack to put a container of age `dwell` on."""
        raise NotImplementedError

    # ─── Helpers ────────────────────────────────────────────────────

    def _adjacent_blocks(self, bl):
        """Return block indices sharing a side with bl on the block grid
        (up, down, left, right — whichever exist)."""
        rows, cols = self.env.config.block_rows, self.env.block_cols
        row, col = self.env.block_coords(bl)
        adj = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = row + dr, col + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                adj.append(nr * cols + nc)
        return adj

    def _move_container(self, src_bl, src_ba, src_r, src_h, dest, dwell):
        """Move a container from its slot to the top of `dest` in the grid."""
        dest_bl, dest_ba, dest_r = dest
        dest_h = self.env._stack_height(dest_bl, dest_ba, dest_r)
        assert dest_h < self.env.H, f"Destination {dest} is full"

        self.env.grid[src_bl, src_ba, src_r, src_h] = -1
        self.env.grid[dest_bl, dest_ba, dest_r, dest_h] = dwell


class MinMaxReshuffler(Reshuffler):
    """
    MinMax reshuffle heuristic (Caserta et al., 2009 adapted). "Urgent" = older (leaves sooner).

    For each container above the target (top-down), choose a destination stack (source excluded):
      1. Same block: among stacks whose containers are all younger than the moved one (clean: it
         buries nothing more urgent), pick the one with the oldest such container (tightest fit).
         Empty stacks count as clean but come last (max dwell -inf), so they are kept free.
      2. Adjacent blocks (up/down/left/right on the block grid, in that order): the same rule.
      3. Fallback, whole yard: the stack whose oldest container is youngest (least harm). Empty
         stacks win here, the first in index order, regardless of distance.
    Ties go to the first stack in index order.
    """

    # ─── Destination Selection ──────────────────────────────────────

    def _find_destination(self, src_bl, src_ba, src_r, dwell):
        # Per-stack summaries for the whole yard, computed once per relocation
        # (vectorised; the grid changes after every move so they can't be cached longer).
        open_, smax = self._stack_summaries(src_bl, src_ba, src_r)

        # Step 1: same block
        dest = self._search_block(src_bl, open_, smax, dwell)
        if dest is not None:
            return dest

        # Step 2: adjacent blocks
        for adj_bl in self._adjacent_blocks(src_bl):
            dest = self._search_block(adj_bl, open_, smax, dwell)
            if dest is not None:
                return dest

        # Step 3: fallback
        return self._least_harmful_stack(open_, smax)

    def _stack_summaries(self, src_bl, src_ba, src_r):
        """
        open_: (B, Ba, R) bool — stack has a free tier and is not the source stack.
        smax:  (B, Ba, R) float — max dwell in the stack, -inf if empty.
        """
        grid = self.env.grid
        heights = (grid >= 0).sum(axis=3)
        open_ = heights < self.env.H
        open_ &= self.env.same_size(src_bl)[:, None, None] & self.env.exists
        open_[src_bl, src_ba, src_r] = False
        # Empty slots are -1 and dwell >= 0, so the raw max is the oldest container.
        smax = grid.max(axis=3).astype(np.float64)
        smax[heights == 0] = -np.inf
        return open_, smax

    def _search_block(self, bl, open_, smax, dwell):
        """
        Search within block `bl` for a valid destination: an open stack with
        max_dwell < dwell. Among those, pick the highest max_dwell (first in
        (ba, r) order on ties). Returns None if no candidate.
        """
        block_smax = smax[bl].ravel()
        idx = np.flatnonzero(open_[bl].ravel() & (block_smax < dwell))
        if idx.size == 0:
            return None
        best = int(idx[np.argmax(block_smax[idx])])
        ba, r = divmod(best, self.env.R)
        return (bl, ba, r)

    def _least_harmful_stack(self, open_, smax):
        """
        Fallback when neither the source block nor its adjacent blocks has a clean stack.
        Pick the open stack with the lowest max_dwell across the whole yard (empty stacks
        first; first in (bl, ba, r) order on ties).
        """
        idx = np.flatnonzero(open_.ravel())
        if idx.size == 0:
            raise RuntimeError("No valid reshuffle destination — yard is full")
        best = int(idx[np.argmin(smax.ravel()[idx])])
        bl, rem = divmod(best, self.env.Ba * self.env.R)
        ba, r = divmod(rem, self.env.R)
        return (bl, ba, r)


class RankedReshuffler(Reshuffler):
    """
    Ranked reshuffle rule (MinMax extended with distance and stack shape).

    For each container above the target (top-down), every open stack in the yard except the source
    is ranked by, in order (lowest first):
      1. shape excess: tiers the stack would stand above its in-block neighbours beyond cliff_tol
         (mean over the neighbours, as the cliff reward) plus tiers above its pyramid cap
         (env.stack_caps); 0 = safe. If no stack is safe, the least unsafe one wins.
      2. not clean: clean = empty, or every container in it is younger than the moved one (it buries
         nothing more urgent), as in MinMax.
      3. block distance from the source block (the reward's same / adjacent / far reshuffle cost).
      4. harm: clean stacks by their oldest container, oldest first (tightest fit; empty stacks
         last, kept free); dirty stacks by their oldest container, youngest first (least harm).
      5. bay + row distance from the source stack (crane travel of the move): decides between
         equal fits, e.g. which empty stack.
      6. new height, lowest first (flatter yard).
      7. closer to the block centre first (pyramid > flat).
      8. index (deterministic).
    """

    def _find_destination(self, src_bl, src_ba, src_r, dwell):
        env, grid = self.env, self.env.grid
        B, Ba, R, H = env.B, env.Ba, env.R, env.H
        heights = (grid >= 0).sum(axis=3)                    # (B, Ba, R), container still at source
        open_ = heights < H
        open_ &= env.same_size(src_bl)[:, None, None] & env.exists
        open_[src_bl, src_ba, src_r] = False
        if not open_.any():
            raise RuntimeError("No valid reshuffle destination — yard is full")

        # Shape after the move: the source has one container less, the destination one more.
        after = heights.copy()
        after[src_bl, src_ba, src_r] -= 1
        h_new = heights + 1
        pad = np.pad(np.where(env.exists, after, -1), ((0, 0), (1, 1), (1, 1)), constant_values=-1)
        nbs = np.stack([pad[:, :-2, 1:-1], pad[:, 2:, 1:-1],
                        pad[:, 1:-1, :-2], pad[:, 1:-1, 2:]], -1)     # 4 neighbours, -1 = none
        real = nbs >= 0
        tol = env.reward_calc.config.cliff_tol
        gaps = np.where(real, np.maximum(0, h_new[..., None] - nbs - tol), 0)
        cliff = gaps.sum(-1) / np.maximum(real.sum(-1), 1)
        excess = cliff + np.maximum(0, h_new - env.stack_caps[None])

        smax = grid.max(axis=3)                               # oldest per stack; -1 when empty
        clean = smax < dwell
        harm = np.where(clean, -smax, smax)        # empty: -(-1) = 1, after every clean fit
        block_dist = env.block_dist(np.arange(B), src_bl).reshape(B, 1, 1) * np.ones((1, Ba, R))
        bay = np.arange(Ba).reshape(1, Ba, 1)
        row = np.arange(R).reshape(1, 1, R)
        inblock = np.abs(bay - src_ba) + np.abs(row - src_r) + np.zeros((B, 1, 1))
        centre = np.broadcast_to(env.centre_depth[None], (B, Ba, R))

        idx = np.flatnonzero(open_)
        keys = [k.ravel()[idx] for k in (excess, ~clean, block_dist, harm, inblock, h_new, -centre)]
        order = np.lexsort([idx] + keys[::-1])               # lexsort: last key is the primary
        best = int(idx[order[0]])
        bl, rem = divmod(best, Ba * R)
        ba, r = divmod(rem, R)
        return (bl, ba, r)


RESHUFFLERS = {"minmax": MinMaxReshuffler, "ranked": RankedReshuffler}
