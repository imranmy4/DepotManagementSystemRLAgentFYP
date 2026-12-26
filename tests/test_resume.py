"""--resume continues a run with its own config snapshot, never the current config.ini."""
import argparse
import dataclasses
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import train  # noqa: E402

from depot import config as configloader
from depot.config import TrainConfig
from depot.env import DepotConfig
from depot.reward import RewardConfig


def _args(**given):
    """argparse namespace as train.main() builds it: every config field, None unless given."""
    ns = argparse.Namespace()
    for dc in (DepotConfig, RewardConfig, TrainConfig):
        for f in dataclasses.fields(dc):
            setattr(ns, f.name, given.get(f.name))
    return ns


def _snapshot(run_dir):
    depot = DepotConfig(max_in=3, reshuffler="ranked")
    reward = RewardConfig(w_late=1.5)
    train_cfg = TrainConfig(learning_rate=5e-5, total_timesteps=1_000_000, slot_age_scale=4.2)
    configloader.dump_configs(str(Path(run_dir) / "config_used.ini"),
                              {"depot": depot, "reward": reward, "train": train_cfg})
    return depot, reward, train_cfg


def test_resume_uses_the_run_snapshot(tmp_path):
    depot, reward, train_cfg = _snapshot(tmp_path)
    d, r, t = train.resume_config(str(tmp_path), _args())
    assert (d, r, t) == (depot, reward, train_cfg)       # not configs/config.ini


def test_resume_applies_only_safe_overrides(tmp_path):
    _snapshot(tmp_path)
    _, _, t = train.resume_config(str(tmp_path), _args(total_timesteps=3_000_000, device="cpu"))
    assert t.total_timesteps == 3_000_000 and t.device == "cpu"
    assert t.learning_rate == 5e-5                         # everything else from the snapshot


def test_resume_refuses_overrides_that_change_the_run(tmp_path):
    _snapshot(tmp_path)
    with pytest.raises(ValueError, match="--learning_rate.*--w_late|--w_late.*--learning_rate"):
        train.resume_config(str(tmp_path), _args(w_late=5.0, learning_rate=1e-3))
