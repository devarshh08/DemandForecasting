"""Shared by every model: save forecasts in one format, and score them."""
import numpy as np
import pandas as pd

from src import config, metrics

Q_COLS = [f"q{q}" for q in config.QUANTILES]         # q0.05 ... q0.95
FORECASTS = config.RESULTS / "forecasts"


def save_forecast(df, model, seed=0):
    """df needs: item_id, d, split, sales, and the 11 quantile columns."""
    FORECASTS.mkdir(parents=True, exist_ok=True)
    df = df[["item_id", "d", "split", "sales"] + Q_COLS]
    assert len(df) == 3 * config.HORIZON * df["item_id"].nunique(), "missing or extra rows"
    assert df[Q_COLS].notna().all().all(), "some forecasts are empty"
    df.to_parquet(FORECASTS / f"{model}_seed{seed}.parquet", index=False)


def training_scales(df):
    """Naive scale of every product, from the training period only (for RMSSE)."""
    train = df[df["split"] == "train"].sort_values(["item_id", "d"])
    return train.groupby("item_id")["sales"].apply(lambda s: metrics.naive_scale(s.to_numpy())).to_dict()


def score_split(forecast, scales, split="val"):
    """Score one block. Use 'val' while building; 'test' only in Step 8."""
    f = forecast[forecast["split"] == split]
    return metrics.score(f["sales"].to_numpy(), f[Q_COLS].to_numpy(), f["item_id"].to_numpy(), scales)