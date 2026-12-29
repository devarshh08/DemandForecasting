"""Step 10 tests: the ordering rule and the costs, checked by hand."""
import numpy as np
import pytest

from src import config
from src.inventory import best_quantile, order_quantity, summarise


def test_newsvendor_quantile():
    assert best_quantile(0.40, 0.10) == pytest.approx(0.8)


def test_order_reads_the_right_quantile():
    q_pred = 100 * np.array([config.QUANTILES])      # the forecast at level 0.8 is 80 units
    assert order_quantity(q_pred, 0.8)[0] == 80
    assert order_quantity(q_pred, 0.75)[0] == 75     # halfway between the 0.7 and 0.8 quantiles


def test_costs_by_hand():
    # $10 product. Day 1: 2 short -> 2 * 10 * 0.4 = 8. Day 2: 3 left -> 3 * 10 * 0.1 = 3
    s = summarise(np.array([5.0, 5.0]), np.array([10.0, 10.0]), np.array([3.0, 8.0]))
    assert s["short_cost"] == pytest.approx(8)
    assert s["left_cost"] == pytest.approx(3)
    assert s["demand_met_%"] == pytest.approx(80)