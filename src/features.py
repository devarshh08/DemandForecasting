"""Step 5a: turn the long table into features LightGBM can learn from.

Rule: every sales feature is at least 28 days old, so nothing leaks from the future.
"""
import pandas as pd

from src import config

LAGS = [28, 35, 42, 49, 56]
WINDOWS = [7, 28, 91]
CATEGORICAL = ["item_id", "dept_id", "event_name_1", "event_type_1"]


def add_features(df):
    df = df.sort_values(["item_id", "d"]).reset_index(drop=True)
    by_item = df.groupby("item_id")

    # 1. Past sales: the same weekday, 4 to 8 weeks ago
    for lag in LAGS:
        df[f"lag_{lag}"] = by_item["sales"].shift(lag)

    # 2. Recent level, how much it moves, and how often nothing sells
    df["old_sales"] = by_item["sales"].shift(config.HORIZON)
    df["old_zero"] = (df["old_sales"] == 0).astype(float).where(df["old_sales"].notna())
    old = df.groupby("item_id")
    for w in WINDOWS:
        df[f"mean_{w}"] = old["old_sales"].transform(lambda s: s.rolling(w, min_periods=1).mean())
    df["std_28"] = old["old_sales"].transform(lambda s: s.rolling(28, min_periods=2).std())
    df["zero_share_28"] = old["old_zero"].transform(lambda s: s.rolling(28, min_periods=1).mean())

    # 3. Calendar: known in advance (snap is already a column)
    df["weekday"] = df["date"].dt.dayofweek
    df["day_of_month"] = df["date"].dt.day
    df["month"] = df["date"].dt.month

    # 4. Price: known in advance
    df["price_vs_last_week"] = df["sell_price"] / by_item["sell_price"].shift(7)
    usual = by_item["sell_price"].transform(lambda s: s.rolling(365, min_periods=1).mean())
    df["price_vs_usual"] = df["sell_price"] / usual

    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    return df.drop(columns=["old_sales", "old_zero"])


FEATURES = (
    CATEGORICAL
    + [f"lag_{lag}" for lag in LAGS]
    + [f"mean_{w}" for w in WINDOWS]
    + ["std_28", "zero_share_28", "weekday", "day_of_month", "month", "snap",
       "sell_price", "price_vs_last_week", "price_vs_usual"]
)