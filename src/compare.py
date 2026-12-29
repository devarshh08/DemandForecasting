"""Step 8: compare every model on the same split, by demand type, and check the gaps are real.

Run from the project root:
    python -m src.compare val      (while building)
    python -m src.compare test     (the final exam)
"""
import sys

import numpy as np
import pandas as pd

from src import config, metrics
from src.evaluate import FORECASTS, Q_COLS, score_split, training_scales

REFERENCE = "lightgbm"                               # every model is compared with this one
QUANTILES = np.array(config.QUANTILES)


def load_forecasts():
    """{model: [forecast table per seed]}, all sorted the same way."""
    models = {}
    for path in sorted(FORECASTS.glob("*_seed*.parquet")):
        name = path.stem.rsplit("_seed", 1)[0]
        f = pd.read_parquet(path)
        f["item_id"] = f["item_id"].astype(str)
        models.setdefault(name, []).append(f.sort_values(["item_id", "d"]).reset_index(drop=True))
    first = next(iter(models.values()))[0]
    for name, seeds in models.items():               # everyone must be marked on the same answers
        for f in seeds:
            assert f["d"].equals(first["d"]) and f["item_id"].equals(first["item_id"]), name
            assert np.allclose(f["sales"], first["sales"]), name
    return models


def loss_per_product(f):
    """Average pinball loss of each product."""
    diff = f["sales"].to_numpy()[:, None] - f[Q_COLS].to_numpy()
    loss = np.maximum(QUANTILES * diff, (QUANTILES - 1) * diff).mean(axis=1)
    return pd.Series(loss).groupby(f["item_id"].to_numpy()).mean()


def bootstrap_gap(a, b, rounds=2000):
    """Pinball gap a - b in %, with a 95% interval from re-drawing the products at random."""
    rng = np.random.default_rng(0)
    pick = rng.integers(0, len(a), (rounds, len(a)))
    gaps = 100 * (a.to_numpy()[pick].mean(1) / b.to_numpy()[pick].mean(1) - 1)
    return 100 * (a.mean() / b.mean() - 1), *np.percentile(gaps, [2.5, 97.5])


def compare(split):
    df = pd.read_parquet(config.PROCESSED / "subset.parquet")
    df["item_id"] = df["item_id"].astype(str)
    scales = training_scales(df)
    types = pd.read_csv(config.PROCESSED / "segments.csv").set_index("item_id")["demand_type"]
    models = load_forecasts()

    overall, by_type, losses = {}, {}, {}
    for name, seeds in models.items():
        scores = pd.DataFrame([score_split(f, scales, split) for f in seeds])
        overall[name] = scores.mean()
        overall[name]["pinball_seed_gap"] = scores["pinball"].max() - scores["pinball"].min()
        per_seed = [loss_per_product(f[f["split"] == split]) for f in seeds]
        losses[name] = sum(per_seed) / len(per_seed)
        by_type[name] = losses[name].groupby(types).mean()

    overall = pd.DataFrame(overall).T.sort_values("pinball")
    by_type = pd.DataFrame(by_type).T.loc[overall.index, ["smooth", "erratic", "intermittent", "lumpy"]]
    gaps = pd.DataFrame({n: bootstrap_gap(l, losses[REFERENCE]) for n, l in losses.items() if n != REFERENCE},
                        index=["gap_%", "low", "high"]).T.sort_values("gap_%")
    gaps["real?"] = np.where((gaps["low"] > 0) | (gaps["high"] < 0), "yes", "no")
    return overall, by_type, gaps


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "val"
    overall, by_type, gaps = compare(split)
    print(f"=== {split}: overall (average over seeds) ===\n{overall.round(3).to_string()}")
    print(f"\n=== {split}: pinball by demand type ===\n{by_type.round(3).to_string()}")
    print(f"\n=== {split}: pinball gap vs {REFERENCE}, with 95% interval ===\n{gaps.round(1).to_string()}")
    overall.to_csv(config.RESULTS / f"overall_{split}.csv")
    by_type.to_csv(config.RESULTS / f"by_type_{split}.csv")
    gaps.to_csv(config.RESULTS / f"gaps_{split}.csv")