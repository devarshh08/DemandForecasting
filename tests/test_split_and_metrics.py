"""Step 3 tests. Run from the project root:  python -m pytest"""
import numpy as np
import pandas as pd
import pytest

from src import config, metrics


# ---------- the split ----------
def test_blocks_are_28_days_each():
    assert config.VAL_END - config.TRAIN_END == config.HORIZON
    assert config.CAL_END - config.VAL_END == config.HORIZON
    assert config.TEST_END - config.CAL_END == config.HORIZON


def test_split_is_in_time_order():
    path = config.PROCESSED / "subset.parquet"
    if not path.exists():
        pytest.skip("run python -m src.data first")
    df = pd.read_parquet(path, columns=["d", "split"])
    days = df.groupby("split", observed=True)["d"].agg(["min", "max"])
    assert days.loc["train", "max"] < days.loc["val", "min"]
    assert days.loc["val", "max"] < days.loc["cal", "min"]
    assert days.loc["cal", "max"] < days.loc["test", "min"]


# ---------- the metrics, checked against answers worked out by hand ----------
def test_mae():
    assert metrics.mae(np.array([10.0, 4.0]), np.array([8.0, 5.0])) == 1.5


def test_pinball_punishes_the_right_side():
    q = np.array([0.9])
    too_low = metrics.pinball(np.array([10.0]), np.array([[8.0]]), q)    # 0.9 * 2
    too_high = metrics.pinball(np.array([10.0]), np.array([[12.0]]), q)  # 0.1 * 2
    assert too_low == pytest.approx(1.8)
    assert too_high == pytest.approx(0.2)


def test_coverage_counts_the_ends():
    y = np.array([0.0, 5.0, 9.0, 20.0])
    assert metrics.coverage(y, np.zeros(4), np.full(4, 9.0)) == 0.75


def test_rmsse():
    scale = metrics.naive_scale(np.array([1.0, 3.0, 1.0]))               # changes +2, -2
    assert scale == 4.0
    y, point = np.array([5.0, 5.0]), np.array([3.0, 7.0])                # both miss by 2
    assert metrics.rmsse(y, point, np.array(["a", "a"]), {"a": scale}) == 1.0


def test_perfect_forecast_scores_zero():
    y = np.array([3.0, 7.0])
    s = metrics.score(y, np.repeat(y[:, None], 11, axis=1), np.array(["a", "b"]), {"a": 1.0, "b": 1.0})
    assert s["mae"] == s["rmsse"] == s["pinball"] == s["width_90"] == 0
    assert s["coverage_90"] == 1