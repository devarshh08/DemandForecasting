"""Step 9 test: calibration must repair a range that is too narrow."""
import numpy as np
import pandas as pd

from src import config
from src.calibrate import calibrate, report
from src.evaluate import Q_COLS


def test_calibration_repairs_narrow_ranges():
    rng = np.random.default_rng(0)

    def block(n=5000):
        f = pd.DataFrame({"item_id": "a", "sales": rng.normal(100, 10, n)})
        for level, col in zip(config.QUANTILES, Q_COLS):
            f[col] = 100 + 10 * (level - 0.5)        # far too narrow: 95.5 to 104.5
        return f

    cal, test = block(), block()
    assert report(test)["coverage"] < 0.5
    assert abs(report(calibrate(cal, test, {"a": "smooth"}))["coverage"] - 0.9) < 0.02