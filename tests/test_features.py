"""Step 5 test: no feature may use sales newer than the forecast day."""
import pandas as pd
import pytest

from src import config
from src.features import FEATURES, add_features


def test_features_never_see_the_future():
    path = config.PROCESSED / "subset.parquet"
    if not path.exists():
        pytest.skip("run python -m src.data first")
    df = pd.read_parquet(path)
    df = df[df["item_id"].isin(df["item_id"].unique()[:20]) & (df["d"] <= config.VAL_END)]

    changed = df.copy()                              # ruin every sale after the forecast day
    changed.loc[changed["d"] > config.TRAIN_END, "sales"] = 9999

    a, b = add_features(df), add_features(changed)
    val = a["d"] > config.TRAIN_END
    pd.testing.assert_frame_equal(a.loc[val, FEATURES], b.loc[val, FEATURES])