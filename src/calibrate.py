"""Step 9: conformal calibration. Measure how far off each quantile was in the
calibration block, then shift the test forecasts by that amount.

Run from the project root:  python -m src.calibrate
"""
import numpy as np
import pandas as pd

from src import config, metrics
from src.compare import load_forecasts
from src.evaluate import Q_COLS

CALIBRATED = config.RESULTS / "calibrated"


def conformal_shift(y, q_pred, level):
    """The shift that would have put `level` of the actual sales at or below this quantile."""
    errors = np.sort(y - q_pred)
    rank = int(np.ceil((len(errors) + 1) * level))   # the +1 is the conformal safety margin
    return errors[min(rank, len(errors)) - 1]


def calibrate(cal, test, types):
    """Learn one shift per demand type and quantile on `cal`, apply it to `test`."""
    test = test.copy()
    cal_type = cal["item_id"].map(types).to_numpy()
    test_type = test["item_id"].map(types).to_numpy()
    q = test[Q_COLS].to_numpy(dtype=float).copy()
    for t in np.unique(cal_type):
        a, b = cal_type == t, test_type == t
        for j, level in enumerate(config.QUANTILES):
            q[b, j] += conformal_shift(cal["sales"].to_numpy()[a], cal[Q_COLS[j]].to_numpy()[a], level)
    test[Q_COLS] = np.sort(np.clip(q, 0, None), axis=1)
    return test


def report(f):
    y, q = f["sales"].to_numpy(), f[Q_COLS].to_numpy()
    return {
        "coverage": metrics.coverage(y, q[:, 0], q[:, -1]),
        "below": float(np.mean(y < q[:, 0])),        # target: at most 5%
        "above": float(np.mean(y > q[:, -1])),       # target: 5%
        "width": metrics.width(q[:, 0], q[:, -1]),
        "pinball": metrics.pinball(y, q),
    }


if __name__ == "__main__":
    CALIBRATED.mkdir(parents=True, exist_ok=True)
    types = pd.read_csv(config.PROCESSED / "segments.csv").set_index("item_id")["demand_type"]
    rows = []
    for name, seeds in load_forecasts().items():
        for seed, f in enumerate(seeds):
            test = f[f["split"] == "test"]
            fixed = calibrate(f[f["split"] == "cal"], test, types)
            fixed.to_parquet(CALIBRATED / f"{name}_seed{seed}.parquet", index=False)
            rows.append({"model": name, "when": "before", **report(test)})
            rows.append({"model": name, "when": "after", **report(fixed)})
    table = pd.DataFrame(rows).groupby(["model", "when"]).mean()
    table = table.reindex(["before", "after"], level="when")
    print(table.round(3).to_string())
    table.to_csv(config.RESULTS / "calibration_test.csv")