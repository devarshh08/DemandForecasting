"""Step 5b: LightGBM. One model per quantile, two seeds.

Run from the project root:  python -m src.lightgbm_model
"""
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import config
from src.evaluate import Q_COLS, save_forecast, score_split, training_scales
from src.features import CATEGORICAL, FEATURES, add_features

TRAIN_DAYS = 730                                     # learn from the last two training years
PARAMS = {
    "objective": "quantile",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "verbosity": -1,
}


def training_rows(df):
    """Last two training years, without days the store was shut (Christmas)."""
    rows = df[(df["split"] == "train") & (df["d"] > config.TRAIN_END - TRAIN_DAYS)]
    store_total = rows.groupby("d")["sales"].transform("sum")
    return rows[store_total > 100]


def train_and_predict(df, seed):
    train, val = training_rows(df), df[df["split"] == "val"]
    future = df[df["split"] != "train"].copy()       # val, cal and test
    train_set = lgb.Dataset(train[FEATURES], train["sales"], categorical_feature=CATEGORICAL,
                            free_raw_data=False)
    val_set = lgb.Dataset(val[FEATURES], val["sales"], reference=train_set, free_raw_data=False)

    importance = np.zeros(len(FEATURES))
    for q, col in zip(config.QUANTILES, Q_COLS):
        model = lgb.train({**PARAMS, "alpha": q, "seed": seed}, train_set, num_boost_round=1000,
                          valid_sets=[val_set], callbacks=[lgb.early_stopping(50, verbose=False)])
        future[col] = model.predict(future[FEATURES])
        importance += model.feature_importance("gain") / len(Q_COLS)
        print(f"  seed {seed}  quantile {q:<4}  trees {model.best_iteration}", flush=True)

    # Sales can't be negative, and quantiles must go up in order
    future[Q_COLS] = np.sort(np.clip(future[Q_COLS].to_numpy(), 0, None), axis=1)
    return future, pd.Series(importance / importance.sum(), index=FEATURES)


if __name__ == "__main__":
    df = add_features(pd.read_parquet(config.PROCESSED / "subset.parquet"))
    scales = training_scales(df)
    for seed in config.SEEDS:
        start = time.time()
        forecast, importance = train_and_predict(df, seed)
        save_forecast(forecast, "lightgbm", seed)
        scores = score_split(forecast, scales, "val")
        print(f"seed {seed} validation ({time.time() - start:.0f}s):",
              {k: round(v, 3) for k, v in scores.items()})
    print("\nTop features:")
    print(importance.sort_values(ascending=False).head(8).round(3).to_string())