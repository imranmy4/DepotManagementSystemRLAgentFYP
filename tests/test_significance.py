"""Tests for the paired significance test (training/significance.py)."""
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from significance import (NFR1A_METRICS, SignificanceConfig, bootstrap_ci, compare,  # noqa: E402
                          episode_values, holm, sign_flip_p)

KEYS = ("reshuffles", "crane_travel", "yard_dwell")


def rng():
    return np.random.default_rng(1)


def test_sign_flip_matches_all_flips_enumerated():
    diff = np.array([0.4, -0.1, 0.9, 0.3, -0.5, 1.2, 0.7, 0.2])
    flips = np.array(list(itertools.product([-1, 1], repeat=diff.size)))
    exact = (np.abs((flips * diff).mean(axis=1)) >= abs(diff.mean()) - 1e-12).mean()
    assert sign_flip_p(diff, 50_000, rng()) == pytest.approx(exact, abs=0.01)


def test_identical_policies_show_no_difference():
    assert sign_flip_p(np.zeros(50), 2000, rng()) == 1.0


def test_false_alarm_rate_is_near_alpha():
    g = rng()
    hits = sum(sign_flip_p(g.normal(size=30), 500, g) < 0.05 for _ in range(600))
    assert 0.02 < hits / 600 < 0.08


def test_interval_surrounds_the_mean():
    diff = rng().normal(2.0, 1.0, 200)
    low, high = bootstrap_ci(diff, 5000, 0.05, rng())
    assert low < diff.mean() < high
    assert high - low == pytest.approx(2 * 1.96 / np.sqrt(200), rel=0.2)


def test_holm_known_values():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.6, 0.9]) == pytest.approx([1.0, 1.0])


def test_per_release_metrics_are_pooled():
    res = {"reshuffles": np.array([0.0, 10.0]), "outbound": np.array([100.0, 300.0])}
    assert episode_values(res, NFR1A_METRICS[0]).mean() == pytest.approx(100 * 10 / 400)


def test_compare_gives_the_direction():
    g = rng()
    base = {k: g.normal(10, 1, 50) for k in KEYS} | {"outbound": np.full(50, 100.0)}
    agent = dict(base, reshuffles=base["reshuffles"] - 5, yard_dwell=base["yard_dwell"] + 5)
    rows = compare(agent, {"Planner": base}, NFR1A_METRICS, SignificanceConfig(n_resamples=2000))
    assert [r["verdict"] for r in rows] == ["agent lower", "no difference shown", "AGENT HIGHER"]
