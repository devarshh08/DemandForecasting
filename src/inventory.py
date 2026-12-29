"""Step 10: turn forecasts into orders, and orders into money.

Newsvendor rule: order the quantile  shortage / (shortage + holding).
Run from the project root:  python -m src.inventory
"""
import numpy as np
import pandas as pd

from src import config
from src.calibrate import CALIBRATED
from src.evaluate import Q_COLS

SHORTAGE = 0.40                                      # lost profit per missed sale, share of price
HOLDING = 0.10                                       # cost per unit left over, share of price
QUANTILES = np.array(config.QUANTILES)


def best_quantile(shortage, holding):
    return shortage / (shortage + holding)


def order_quantity(q_pred, level):
    """Read the forecast at any quantile level (straight line between the 11 we have), in whole units."""
    level = float(np.clip(level, QUANTILES[0], QUANTILES[-1]))
    j = int(np.clip(np.searchsorted(QUANTILES, level), 1, len(QUANTILES) - 1))
    w = (level - QUANTILES[j - 1]) / (QUANTILES[j] - QUANTILES[j - 1])
    return np.floor((1 - w) * q_pred[:, j - 1] + w * q_pred[:, j] + 0.5)


def simulate(sales, price, order, shortage=SHORTAGE, holding=HOLDING):
    """Every day stands alone: no stock is carried over to the next day."""
    short = np.maximum(sales - order, 0)
    left = np.maximum(order - sales, 0)
    return pd.DataFrame({"short_cost": short * price * shortage, "left_cost": left * price * holding,
                         "short": short, "left": left})


def summarise(sales, price, order, shortage=SHORTAGE, holding=HOLDING):
    s = simulate(sales, price, order, shortage, holding)
    return {
        "cost": s["short_cost"].sum() + s["left_cost"].sum(),
        "short_cost": s["short_cost"].sum(),
        "left_cost": s["left_cost"].sum(),
        "demand_met_%": 100 * (1 - s["short"].sum() / sales.sum()),
    }


def load_calibrated():
    """{model: [calibrated test forecast per seed]}, with each product's price attached."""
    prices = pd.read_parquet(config.PROCESSED / "subset.parquet", columns=["item_id", "d", "sell_price"])
    prices["item_id"] = prices["item_id"].astype(str)
    models = {}
    for path in sorted(CALIBRATED.glob("*_seed*.parquet")):
        f = pd.read_parquet(path)
        f["item_id"] = f["item_id"].astype(str)
        f = f.merge(prices, on=["item_id", "d"], how="left")
        models.setdefault(path.stem.rsplit("_seed", 1)[0], []).append(f)
    return models


def cost_table(models, shortage=SHORTAGE, holding=HOLDING, level=None):
    level = best_quantile(shortage, holding) if level is None else level
    rows = {}
    for name, seeds in models.items():
        runs = [summarise(f["sales"].to_numpy(), f["sell_price"].to_numpy(),
                          order_quantity(f[Q_COLS].to_numpy(), level), shortage, holding) for f in seeds]
        rows[name] = pd.DataFrame(runs).mean()
    return pd.DataFrame(rows).T.sort_values("cost")


if __name__ == "__main__":
    models = load_calibrated()
    level = best_quantile(SHORTAGE, HOLDING)
    table = cost_table(models)
    median = cost_table(models, level=0.5)["cost"]   # the same models, ordering the middle forecast
    table["saved_vs_naive_%"] = 100 * (1 - table["cost"] / table.loc["seasonal_naive", "cost"])
    table["saved_vs_median_%"] = 100 * (1 - table["cost"] / median)
    print(f"Order quantile: {level:.2f}   (28 days, {config.STORE} {config.CATEGORY}, costs in $)")
    print(table.round(1).to_string())
    table.to_csv(config.RESULTS / "inventory_test.csv")

    print("\nDoes the ranking hold for other cost ratios? Cost in $:")
    ratios = {"1:1": (0.25, 0.25), "4:1": (0.40, 0.10), "9:1": (0.45, 0.05)}
    other = pd.DataFrame({f"{k} (q{best_quantile(*v):.2f})": cost_table(models, *v)["cost"]
                          for k, v in ratios.items()}).loc[table.index]
    print(other.round(0).to_string())
    other.to_csv(config.RESULTS / "inventory_ratios.csv")