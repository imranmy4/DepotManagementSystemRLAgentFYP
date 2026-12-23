"""Config: INI file <-> dataclasses <-> CLI overrides.

The dataclasses (DepotConfig, RewardConfig, TrainConfig here, EvalConfig in
training/evaluate.py) are the single source of truth for field names, types, and
defaults. This module just moves values between them, a config.ini, and argparse —
it hardcodes no field names itself. load_run_config rebuilds the depot and reward
settings a run was trained with, from its config_used.ini snapshot.

Precedence (lowest to highest):
    dataclass defaults  <  config.ini  <  CLI override

Typical use:
    parser = read_ini()                                      # configs/config.ini
    depot  = load_dataclass(DepotConfig, parser, "depot")   # ini, or defaults
    add_cli_args(ap, DepotConfig)                            # --n_blocks, ...
    depot  = apply_cli(depot, args)                          # CLI overrides
"""
import os
import math
import configparser
from dataclasses import dataclass, fields, replace
from typing import get_type_hints

from depot import paths
from depot.env import DepotConfig
from depot.reward import LEGACY_REWARD_FIELDS, RewardConfig


def _str2bool(v):
    """ini/CLI string -> bool ("1", "true", "yes", "on" -> True); used for bool fields only."""
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def _cast(value, typ):
    """Cast a string from configparser/argparse to the dataclass field type."""
    if isinstance(value, typ):
        return value
    if typ is bool:
        return _str2bool(value)
    return typ(value)


def read_ini(path=None):
    """Parse an ini file (default configs/config.ini); values stay strings until _cast."""
    parser = configparser.ConfigParser()
    parser.read(path or paths.CONFIG_INI)
    return parser


def load_dataclass(dc_type, parser, section):
    """Build a dc_type instance from [section]; absent keys fall back to defaults.

    Raises if the section contains a key that isn't a field of the dataclass —
    that's almost always a typo and silently ignoring it would be worse. Fields of earlier
    reward versions (LEGACY_REWARD_FIELDS) are skipped so old run snapshots still load.
    """
    hints = get_type_hints(dc_type)
    legacy = LEGACY_REWARD_FIELDS if dc_type is RewardConfig else frozenset()
    kwargs = {}
    if parser.has_section(section):
        for key, val in parser.items(section):
            if key in legacy:
                continue
            if key not in hints:
                raise KeyError(f"[{section}] has unknown key '{key}' (not a {dc_type.__name__} field)")
            kwargs[key] = _cast(val, hints[key])
    return dc_type(**kwargs)


def add_cli_args(parser, dc_type):
    """Add an optional --<field> argument for every field of dc_type.

    Defaults are None so apply_cli can tell "user passed it" from "left unset".
    """
    hints = get_type_hints(dc_type)
    for name, typ in hints.items():
        argtype = _str2bool if typ is bool else typ
        parser.add_argument(f"--{name}", type=argtype, default=None,
                            help=f"override {name} ({typ.__name__})")


def apply_cli(instance, args):
    """Return `instance` with any provided --field CLI overrides applied."""
    overrides = {f.name: getattr(args, f.name) for f in fields(instance)
                 if getattr(args, f.name, None) is not None}
    return replace(instance, **overrides) if overrides else instance


def dump_configs(path, sections):
    """Write {section_name: dataclass_instance} to an ini file (config snapshot)."""
    parser = configparser.ConfigParser()
    for section, inst in sections.items():
        parser[section] = {f.name: str(getattr(inst, f.name)) for f in fields(inst)}
    with open(path, "w") as fh:
        parser.write(fh)


@dataclass
class TrainConfig:
    total_timesteps: int = 2_000_000
    n_envs: int = 8
    device: str = "cpu"
    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 256
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    # Small entropy bonus to keep exploring
    ent_coef: float = 0.01
    # Early-stop the epoch loop once the policy moves more than this KL from the old one.
    # Main guard against the high-approx_kl / high-clip_fraction thrashing PPO falls into
    # on long-episode, large-reward regimes. Set 0 to disable (-> None in train()).
    target_kl: float = 0.03
    # Hidden layer sizes of the policy and value heads, comma-separated, when policy = "mlp";
    # ignored by the slot policy.
    net_arch: str = "256,256"
    vf_coef: float = 0.5   # value function loss coefficient (relative to policy loss)
    torch_threads: int = 4   # intra-op threads for the PyTorch update; 0 = PyTorch's default
    # Seed for the model and the training/eval envs (reproducible runs).
    seed: int = 0
    # Policy network: "slot" = per-slot scoring (depot.policy.SlotPolicy, raw observations),
    # "mlp" = flat MLP over the normalised observation (net_arch).
    policy: str = "slot"
    slot_hidden: int = 64          # hidden width of the per-stack / per-slot scorers
    slot_context: int = 64         # size of the yard-summary context vector
    slot_value_hidden: int = 256   # hidden width of the critic (two layers)
    # Give each stack its position in the block (closeness to the centre, depot.shape.centre_depth)
    # as an input, so the policy can tell centre from edge stacks (pyramid shape). False = the
    # inputs of earlier models.
    slot_position: bool = False
    # Ages enter the network as log(1 + age) / scale. 0 = derive it from the training age range,
    # log(1 + warmstart_age_max + n_ticks), when the run starts (resolve_age_scale).
    slot_age_scale: float = 0.0
    # Checkpoint evaluation: every eval_freq steps, on the same eval_episodes fixed episodes,
    # spread over eval_envs parallel envs.
    eval_freq: int = 200_000
    eval_episodes: int = 50
    eval_envs: int = 10
    # Save a checkpoint (+ its normalizer) every this many total steps (used by --resume).
    checkpoint_freq: int = 100_000


def resolve_age_scale(depot, train_cfg):
    """train_cfg with slot_age_scale filled in: kept if set, else log(1 + oldest training age),
    the oldest age being warmstart_age_max plus the longest episode's ageing."""
    if train_cfg.slot_age_scale > 0:
        return train_cfg
    longest = max(depot.n_ticks, depot.n_ticks_max)
    return replace(train_cfg,
                   slot_age_scale=float(math.log1p(depot.warmstart_age_max + longest)))


def resolve_config(args=None, ini_path=None):
    """Build (DepotConfig, RewardConfig, TrainConfig) from config.ini plus CLI overrides."""
    parser = read_ini(ini_path)
    depot = load_dataclass(DepotConfig, parser, "depot")
    reward = load_dataclass(RewardConfig, parser, "reward")
    train_cfg = load_dataclass(TrainConfig, parser, "train")

    if args is not None:
        depot = apply_cli(depot, args)
        reward = apply_cli(reward, args)
        train_cfg = apply_cli(train_cfg, args)

    return depot, reward, train_cfg


def _read_snapshot(run_dir):
    snap = os.path.join(run_dir, "config_used.ini")
    if not os.path.exists(snap):
        raise FileNotFoundError(f"no config_used.ini in {run_dir}")
    return read_ini(snap)


def load_run_config(run_dir):
    """(DepotConfig, RewardConfig) a run was trained with, from its config_used.ini snapshot."""
    p = _read_snapshot(run_dir)
    return load_dataclass(DepotConfig, p, "depot"), load_dataclass(RewardConfig, p, "reward")


def load_run_train_config(run_dir):
    """TrainConfig a run was trained with, from its snapshot (fields added later: defaults)."""
    return load_dataclass(TrainConfig, _read_snapshot(run_dir), "train")
