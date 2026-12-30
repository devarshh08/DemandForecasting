"""Step 11a: one small file with the sales history, prices and demand types the dashboard needs.

data/processed is not on GitHub, so the online dashboard cannot read it.
Run from the project root:  python -m src.build_app_data
"""
import pandas as pd

from src import config

HISTORY_DAYS = 84                                    # 12 weeks before the test block

if __name__ == "__main__":
    df = pd.read_parquet(config.PROCESSED / "subset.parquet")
    df = df[df["d"] > config.CAL_END - HISTORY_DAYS]
    df = df[["item_id", "d", "date", "sales", "sell_price", "snap"]].copy()
    df["item_id"] = df["item_id"].astype(str)
    types = pd.read_csv(config.PROCESSED / "segments.csv").set_index("item_id")["demand_type"]
    df["demand_type"] = df["item_id"].map(types)
    out = config.RESULTS / "app_data.parquet"
    df.to_parquet(out, index=False)
    print(f"{len(df):,} rows, {df['item_id'].nunique():,} products, {out.stat().st_size / 1e6:.1f} MB")
