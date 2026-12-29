"""Step 7: Chronos, a pretrained forecaster used with no training ("zero-shot").

Run from the project root (on Colab with a GPU):
    python -m src.chronos_model chronos-2
    python -m src.chronos_model chronos-3-base
Each command makes two forecasts: sales only, then sales plus price, SNAP and events.
"""
import sys
import time

import numpy as np
import pandas as pd
import torch

from src import config
from src.evaluate import Q_COLS, save_forecast, score_split, training_scales

CONTEXT = 1024                                       # days of history it reads (almost 3 years)
COVARIATES = ["sell_price", "snap", "event_type"]    # all known in advance
ORIGINS = {"val": config.TRAIN_END, "cal": config.VAL_END, "test": config.CAL_END}


def load_pipeline(name):
    if name.startswith("chronos-3"):
        from chronos import Chronos3Pipeline as Pipeline
    else:
        from chronos import Chronos2Pipeline as Pipeline
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("model:", name, "  device:", device)
    return Pipeline.from_pretrained(f"amazon/{name}", device_map=device)


def load_data():
    df = pd.read_parquet(config.PROCESSED / "subset.parquet")
    df["item_id"] = df["item_id"].astype(str)
    df["event_type"] = df["event_type_1"].astype(object).fillna("None").astype(str)
    df["snap"] = df["snap"].astype("float32")
    return df


def forecast_block(pipeline, df, origin, use_covariates):
    """Forecast the 28 days after `origin`, showing the model only days up to it."""
    extra = COVARIATES if use_covariates else []
    history = df[(df["d"] <= origin) & (df["d"] > origin - CONTEXT)]
    history = history[["item_id", "date", "sales"] + extra]
    ahead = df[(df["d"] > origin) & (df["d"] <= origin + config.HORIZON)]

    future = ahead[["item_id", "date"] + extra] if use_covariates else None   # never the sales
    out = pipeline.predict_df(history, future_df=future, id_column="item_id",
                              timestamp_column="date", target="sales",
                              prediction_length=config.HORIZON,
                              quantile_levels=config.QUANTILES)
    out = out.rename(columns={str(q): col for q, col in zip(config.QUANTILES, Q_COLS)})
    # Sales can't be negative, and quantiles must go up in order
    out[Q_COLS] = np.sort(out[Q_COLS].clip(lower=0).to_numpy(), axis=1)
    out["item_id"] = out["item_id"].astype(str)
    return ahead[["item_id", "date", "d", "split", "sales"]].merge(
        out[["item_id", "date"] + Q_COLS], on=["item_id", "date"], how="left")


def run(pipeline, df, name):
    scales = training_scales(df)
    for use_covariates in (False, True):
        label = name.replace("-", "") + ("_cov" if use_covariates else "")
        start = time.time()
        forecast = pd.concat([forecast_block(pipeline, df, o, use_covariates) for o in ORIGINS.values()])
        seconds = time.time() - start
        save_forecast(forecast, label)
        scores = score_split(forecast, scales, "val")
        print(f"{label} validation ({seconds:.0f}s for 3 blocks):",
              {k: round(v, 3) for k, v in scores.items()})


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "chronos-2"
    run(load_pipeline(name), load_data(), name)