"""Step 1: build the long table for one store and one category.

Run from the project root:  python -m src.data
"""
import numpy as np
import pandas as pd

from src import config


def build_subset():
    #1. Sales: keep one store and one category, then go from wide to long
    sales = pd.read_csv(config.RAW / "sales_train_evaluation.csv")
    sales = sales[(sales["store_id"] == config.STORE) & (sales["cat_id"] == config.CATEGORY)]
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    df = sales.melt(id_vars=["item_id", "dept_id"], value_vars=day_cols,
                    var_name="d", value_name="sales")
    df["d"] = df["d"].str[2:].astype(int)          # "d_17" -> 17

    #2. Calendar: date, week number, events, and the store's SNAP flag
    cal = pd.read_csv(config.RAW / "calendar.csv", parse_dates=["date"])
    cal["d"] = np.arange(1, len(cal) + 1)          # row 1 is d_1
    cal = cal.rename(columns={config.SNAP_COL: "snap"})
    cal = cal[["d", "date", "wm_yr_wk", "event_name_1", "event_type_1", "snap"]]
    df = df.merge(cal, on="d", how="left")

    #3. Prices: weekly, so join on item and Walmart week number
    prices = pd.read_csv(config.RAW / "sell_prices.csv")
    prices = prices[prices["store_id"] == config.STORE][["item_id", "wm_yr_wk", "sell_price"]]
    df = df.merge(prices, on=["item_id", "wm_yr_wk"], how="left")

    #4. Drop days before a product was on sale (no price yet = not on the shelf)
    df = df[df["sell_price"].notna()].copy()

    #5. Label each day with its block of the split
    df["split"] = pd.cut(df["d"],
                         bins=[0, config.TRAIN_END, config.VAL_END, config.CAL_END, config.TEST_END],
                         labels=["train", "val", "cal", "test"])
    df = df.sort_values(["item_id", "d"]).reset_index(drop=True)
    df["sales"] = df["sales"].astype("float32")
    return df


if __name__ == "__main__":
    df = build_subset()
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.PROCESSED / "subset.parquet", index=False)

    print("rows:", len(df), " products:", df["item_id"].nunique())
    print(df.groupby("split", observed=True)["date"].agg(["min", "max", "count"]))
    print("share of zero-sales days:", round((df["sales"] == 0).mean(), 3))
    print(df.head())