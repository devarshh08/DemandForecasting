"""Step 4: seasonal naive. Next Monday = last Monday.

Run from the project root:  python -m src.seasonal_naive
"""
import numpy as np
import pandas as pd

from src import config
from src.evaluate import Q_COLS, save_forecast, score_split, training_scales

# Last day each block's forecast is allowed to see
ORIGINS = {"val": config.TRAIN_END, "cal": config.VAL_END, "test": config.CAL_END}
ERROR_DAYS = 365                                     # past year of errors sets the range


def forecast_block(sales, origin):
    """sales: table with one row per day and one column per product."""
    history = sales.loc[:origin]                     # nothing after the origin is used
    last_week = history.iloc[-7:].to_numpy()
    blocks, spread = [], None
    for week in range(4):                            # the 28 days, one week at a time
        lag = 7 * (week + 1)                         # how old the copied sales are
        errors = (history - history.shift(lag)).iloc[-ERROR_DAYS:]
        new = errors.quantile(config.QUANTILES).to_numpy()               # (11, products)
        # brand-new products have no errors this old yet: reuse the previous week's
        spread = new if spread is None else np.where(np.isnan(new), spread, new)
        q = last_week[None, :, :] + spread[:, None, :]                   # (11, 7, products)
        q = np.clip(q, 0, None)                      # sales can't be negative
        days = np.arange(origin + 7 * week + 1, origin + 7 * week + 8)
        index = pd.MultiIndex.from_product([days, sales.columns], names=["d", "item_id"])
        blocks.append(pd.DataFrame(q.reshape(len(Q_COLS), -1).T, index=index, columns=Q_COLS))
    return pd.concat(blocks).reset_index()


if __name__ == "__main__":
    df = pd.read_parquet(config.PROCESSED / "subset.parquet")
    sales = df.pivot(index="d", columns="item_id", values="sales")

    forecast = pd.concat([forecast_block(sales, origin) for origin in ORIGINS.values()])
    forecast = forecast.merge(df[["item_id", "d", "split", "sales"]], on=["item_id", "d"])
    save_forecast(forecast, "seasonal_naive")

    print("rows saved:", len(forecast))
    print("validation scores:")
    for name, value in score_split(forecast, training_scales(df), "val").items():
        print(f"  {name:12s} {value:.3f}")