"""Tests for config resolution: the derived age scale and checkpoint frequency."""
import math

from depot.config import TrainConfig, load_dataclass, read_ini, resolve_age_scale
from depot.env import DepotConfig


def test_age_scale_zero_is_derived_from_age_range():
    depot = DepotConfig(warmstart_age_max=365, n_ticks=30)
    cfg = resolve_age_scale(depot, TrainConfig(slot_age_scale=0.0))
    assert math.isclose(cfg.slot_age_scale, math.log1p(365 + 30))


def test_age_scale_manual_value_is_kept():
    cfg = resolve_age_scale(DepotConfig(), TrainConfig(slot_age_scale=2.7))
    assert cfg.slot_age_scale == 2.7


def test_config_ini_train_section_loads():
    cfg = load_dataclass(TrainConfig, read_ini(), "train")
    assert cfg.checkpoint_freq > 0 and cfg.slot_age_scale >= 0


def test_age_scale_uses_the_longest_episode():
    depot = DepotConfig(warmstart_age_max=365, n_ticks=60, n_ticks_max=120)
    cfg = resolve_age_scale(depot, TrainConfig(slot_age_scale=0.0))
    assert math.isclose(cfg.slot_age_scale, math.log1p(365 + 120))
