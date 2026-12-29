"""Step 3: the metrics. Every model is scored by these same functions.

Shapes:  y      = actual sales, one number per product-day       (n,)
         q_pred = forecast quantiles, one column per quantile     (n, 11)
"""
import numpy as np

from src import config

QUANTILES = np.array(config.QUANTILES)
MEDIAN = config.QUANTILES.index(0.5)


def mae(y, point):
    """Average miss, in units."""
    return float(np.mean(np.abs(y - point)))


def pinball(y, q_pred, quantiles=QUANTILES):
    """Pinball loss averaged over all quantiles. Lower is better."""
    diff = y[:, None] - q_pred                       # positive = we forecast too low
    loss = np.maximum(quantiles * diff, (quantiles - 1) * diff)
    return float(loss.mean())


def coverage(y, low, high):
    """Share of actual sales that fall inside the range (ends included)."""
    return float(np.mean((y >= low) & (y <= high)))


def width(low, high):
    """Average width of the range, in units."""
    return float(np.mean(high - low))


def naive_scale(train_sales):
    """How hard one product is to forecast: mean squared day-to-day change in training."""
    return float(np.mean(np.diff(train_sales) ** 2))


def rmsse(y, point, items, scales):
    """Each product's error divided by its naive scale, then averaged over products."""
    scores = []
    for item in np.unique(items):
        scale = scales[item]
        if scale > 0:                                # skip products that never changed
            m = items == item
            scores.append(np.sqrt(np.mean((y[m] - point[m]) ** 2) / scale))
    return float(np.mean(scores))


def score(y, q_pred, items, scales):
    """All metrics for one model, as a dictionary."""
    low, mid, high = q_pred[:, 0], q_pred[:, MEDIAN], q_pred[:, -1]
    return {
        "mae": mae(y, mid),
        "rmsse": rmsse(y, mid, items, scales),
        "pinball": pinball(y, q_pred),
        "coverage_90": coverage(y, low, high),
        "width_90": width(low, high),
    }