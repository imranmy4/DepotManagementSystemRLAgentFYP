"""Per-slot scoring policy for MaskablePPO.

Every action gets its logit from one small scorer per action type (placement, retrieval), each
shared by all positions: a placement is scored from its stack's features, a retrieval from its
slot's and its stack's features, both with a summary of the whole yard as context. Learning "the
oldest accessible container near the crane" is then the same comparison at every slot, instead of
separate output weights per slot as in a flat MLP.

Works on the raw (unnormalised) observation of DepotEnv; the yard dimensions come from
policy_kwargs (`yard=(B, Ba, R, H)`, `max_dist`). With `max_age` (the release deadline in days)
each slot and stack also gets an overdue flag and its distance to the deadline: on the log-age
scale alone, 150 vs 160 days differ by only ~0.01 in the input. With `position` each stack also
gets its closeness to the block centre, so the shared scorer can tell centre from edge stacks.
With `mixed` (20 ft and 40 ft blocks) each stack knows its size and whether it matches the current
order, and the yard summary is also taken over the matching blocks alone: "the oldest box" that
counts is the oldest of the ordered size.
"""
import torch as th
from torch import nn
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy

from depot.shape import centre_depth

def _mlp(n_in, hidden, n_out):
    """Two hidden ReLU layers of width `hidden`, then a linear output of size `n_out`."""
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_out))


class SlotNetwork(nn.Module):
    """Actor: per-action scores (logits). Critic: value features from a yard summary.
    Defaults match TrainConfig (slot_hidden, slot_context, slot_value_hidden); slot_age_scale is
    resolved per run (config.resolve_age_scale; 6.0 here = log(1 + 365) rounded)."""

    # Yard-wide inputs: mode, crane (bl, ba, r), occupancy, mean age, age std,
    # mean of the per-block oldest ages.
    N_GLOBAL = 8

    def __init__(self, yard, max_dist, hidden=64, context=64, value_hidden=256, max_age=None,
                 age_scale=6.0, position=False, mixed=False):
        super().__init__()
        self.B, self.Ba, self.R, self.H = yard
        self.max_dist = float(max_dist)
        self.age_scale = float(age_scale)
        self.max_age = None if max_age is None else float(max_age)
        deadline = 2 if self.max_age else 0
        self.position = bool(position)
        self.mixed = bool(mixed)
        # per-stack features (mixed: 40 ft flag, matches the order)
        self.N_STACK = 10 + deadline + int(self.position) + 2 * int(self.mixed)
        n_global = self.N_GLOBAL + 3 * int(self.mixed)      # order size, fill per size
        n_yard = (4 if self.mixed else 2) * self.N_STACK    # mean and max (all; matching blocks)
        self.N_SLOT = 4 + deadline          # per-slot features (added to the stack's)
        self.n_cells = self.B * self.Ba * self.R * self.H
        self.n_stacks = self.B * self.Ba * self.R
        self.context = nn.Sequential(nn.Linear(n_global + n_yard, context), nn.ReLU())
        self.place_score = _mlp(self.N_STACK + context, hidden, 1)
        self.retrieve_score = _mlp(self.N_STACK + self.N_SLOT + context, hidden, 1)
        self.value_net = nn.Sequential(nn.Linear(context + n_yard, value_hidden), nn.ReLU(),
                                       nn.Linear(value_hidden, value_hidden), nn.ReLU())
        # (Ba, R) closeness to the block centre, the same in every block (0 edge .. 1 inner ring).
        self.register_buffer("centre", th.as_tensor(centre_depth(self.Ba, self.R),
                                                    dtype=th.float32), persistent=False)
        self.latent_dim_pi = self.n_stacks + self.n_cells
        self.latent_dim_vf = value_hidden

    def _parse(self, obs):
        """Split the flat observation into yard tensors (layout of DepotEnv._get_obs)."""
        n, B, Ba, R, H = obs.shape[0], self.B, self.Ba, self.R, self.H
        c, s = self.n_cells, self.n_stacks
        occ = obs[:, :c].view(n, B, Ba, R, H)
        dwell = obs[:, c:2 * c].view(n, B, Ba, R, H)
        o = 2 * c
        height, top, smax, dist = (obs[:, o + i * s:o + (i + 1) * s].view(n, B, Ba, R) for i in range(4))
        sc = obs[:, o + 4 * s:o + 4 * s + 7]             # mode, crane(3), occ_ratio, mean, std
        o += 4 * s + 7
        block_max, mixed = obs[:, o:o + B], obs[:, o + B:]    # mixed: order size, fills, 40 ft flags
        return occ, dwell, height, top, smax, dist, sc, block_max, mixed

    def _age(self, x):
        """Age in days -> log(1 + age) / age_scale (about 0..1 for ages up to a year)."""
        return th.log1p(th.clamp(x, min=0.0)) / self.age_scale

    def _deadline(self, age, present):
        """[overdue flag, (age - deadline) / deadline in [-1, 1]] where a container is present;
        nothing without a deadline."""
        if not self.max_age:
            return []
        p = present.float()
        return [(age > self.max_age).float() * p,
                th.clamp((age - self.max_age) / self.max_age, -1.0, 1.0) * p]

    def _features(self, obs):
        """Observation -> (stack (n,B,Ba,R,N_STACK), slot (n,B,Ba,R,H,N_SLOT),
        yard (n, n_yard): mean and max of the stack features, glob (n, n_global))."""
        occ, dwell, height, top, smax, dist, sc, block_max, mixed = self._parse(obs)
        n, B, Ba, R, H = obs.shape[0], self.B, self.Ba, self.R, self.H
        h = height / H
        size, exists = [], None
        if self.mixed:
            is_40 = mixed[:, 3:].view(n, B, 1, 1).expand(n, B, Ba, R)
            bay = th.arange(Ba, device=obs.device).view(1, 1, Ba, 1)
            exists = (is_40 == 0) | (bay == 0)            # a 40 ft block has one bay
            match = (is_40 == mixed[:, :1].view(n, 1, 1, 1)) & exists
            size = [is_40, match.to(obs.dtype)]
            h = h.masked_fill(~exists, -1.0)              # no neighbour there
        # In-block neighbour heights (up/down/left/right); -1 marks no neighbour.
        pad = nn.functional.pad(h, (1, 1, 1, 1), value=-1.0)
        nb = th.stack([pad[:, :, :-2, 1:-1], pad[:, :, 2:, 1:-1],
                       pad[:, :, 1:-1, :-2], pad[:, :, 1:-1, 2:]], dim=-1)
        nb_real = (nb >= 0).float()
        nb_mean = (nb * nb_real).sum(-1) / nb_real.sum(-1).clamp(min=1)
        nb_max = th.where(nb_real > 0, nb, th.zeros_like(nb)).amax(-1)
        stack = th.stack([
            h, (height >= H).float(), (height == 0).float(), self._age(top), self._age(smax),
            dist / self.max_dist, nb_mean, nb_max,
            self._age(block_max).view(n, B, 1, 1).expand(n, B, Ba, R),
            h - nb_mean,
            *self._deadline(smax, height > 0),
            *([self.centre.expand(n, B, Ba, R)] if self.position else []),
            *size,
        ], dim=-1)                                                       # (n, B, Ba, R, N_STACK)
        if self.mixed:
            stack = stack * exists.unsqueeze(-1)

        tier = th.arange(H, device=obs.device, dtype=obs.dtype).view(1, 1, 1, 1, H)
        above = (height.unsqueeze(-1) - 1 - tier).clamp(min=0) * occ     # containers above the slot
        slot = th.stack([occ, self._age(dwell), above / H, tier.expand_as(occ) / H,
                         *self._deadline(dwell, occ > 0)], dim=-1)

        yard = [stack.mean(dim=(1, 2, 3)), stack.amax(dim=(1, 2, 3))]
        if self.mixed:
            m = match.unsqueeze(-1)
            yard += [(stack * m).sum(dim=(1, 2, 3)) / m.sum(dim=(1, 2, 3)),
                     stack.masked_fill(~m, -1.0).amax(dim=(1, 2, 3))]
        yard = th.cat(yard, dim=-1)
        glob = th.stack([sc[:, 0], sc[:, 1] / max(B - 1, 1), sc[:, 2] / max(Ba - 1, 1),
                         sc[:, 3] / max(R - 1, 1), sc[:, 4],
                         self._age(sc[:, 5]), self._age(sc[:, 6]),
                         self._age(block_max).mean(-1),
                         *(mixed[:, i] for i in range(3 if self.mixed else 0))], dim=-1)
        return stack, slot, yard, glob

    def _actor(self, stack, slot, ctx):
        n = stack.shape[0]
        ctx_s = ctx.view(n, 1, 1, 1, -1).expand(*stack.shape[:4], -1)
        stack_ctx = th.cat([stack, ctx_s], dim=-1)
        place = self.place_score(stack_ctx).view(n, -1)
        # The retrieval head's first layer is linear in [slot, stack, context], so the stack and
        # context part is computed once per stack and shared by its slots (same function as
        # applying the full layer per slot, without repeating that work for every tier).
        first, rest = self.retrieve_score[0], self.retrieve_score[1:]
        w_slot, w_stack = first.weight[:, :self.N_SLOT], first.weight[:, self.N_SLOT:]
        per_stack = nn.functional.linear(stack_ctx, w_stack, first.bias).unsqueeze(4)
        hidden = nn.functional.linear(slot, w_slot) + per_stack
        retrieve = rest(hidden).view(n, -1)
        return th.cat([place, retrieve], dim=1)          # action order of DepotEnv

    def _critic(self, ctx, yard):
        return self.value_net(th.cat([ctx, yard], dim=-1))

    def forward_actor(self, obs):
        stack, slot, yard, glob = self._features(obs)
        return self._actor(stack, slot, self.context(th.cat([glob, yard], dim=-1)))

    def forward_critic(self, obs):
        _, _, yard, glob = self._features(obs)
        return self._critic(self.context(th.cat([glob, yard], dim=-1)), yard)

    def forward(self, obs):
        stack, slot, yard, glob = self._features(obs)
        ctx = self.context(th.cat([glob, yard], dim=-1))
        return self._actor(stack, slot, ctx), self._critic(ctx, yard)


class SlotPolicy(MaskableActorCriticPolicy):
    """MaskablePPO policy whose logits are the SlotNetwork scores."""

    def __init__(self, *args, yard=None, max_dist=None, slot_hidden=64, max_age=None,
                 slot_context=64, slot_value_hidden=256, slot_age_scale=6.0, slot_position=False,
                 mixed=False, **kwargs):
        self.yard, self.max_dist, self.slot_hidden = tuple(yard), max_dist, slot_hidden
        self.max_age = max_age
        self.slot_context, self.slot_value_hidden = slot_context, slot_value_hidden
        self.slot_age_scale = slot_age_scale
        self.slot_position = slot_position
        self.mixed = mixed
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = SlotNetwork(self.yard, self.max_dist, hidden=self.slot_hidden,
                                         context=self.slot_context,
                                         value_hidden=self.slot_value_hidden,
                                         max_age=self.max_age, age_scale=self.slot_age_scale,
                                         position=self.slot_position, mixed=self.mixed)

    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)
        # The scores already are the logits; drop the default linear head and rebuild the
        # optimizer so it only holds parameters that are used.
        self.action_net = nn.Identity()
        for head in (self.mlp_extractor.place_score, self.mlp_extractor.retrieve_score):
            nn.init.orthogonal_(head[-1].weight, gain=0.01)   # near-uniform initial policy
            nn.init.zeros_(head[-1].bias)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1),
                                              **self.optimizer_kwargs)

    def _get_constructor_parameters(self):
        data = super()._get_constructor_parameters()
        data.update(yard=self.yard, max_dist=self.max_dist, slot_hidden=self.slot_hidden,
                    max_age=self.max_age, slot_context=self.slot_context,
                    slot_value_hidden=self.slot_value_hidden, slot_age_scale=self.slot_age_scale,
                    slot_position=self.slot_position, mixed=self.mixed)
        return data
