"""All project settings in one place. Every script imports from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

#The subset: one store, one category
STORE = "CA_3"
CATEGORY = "FOODS"
SNAP_COL = "snap_CA"   #the store's own state's SNAP flag (California: 1st-10th)

#forecast horizon and the time-based split (M5 day numbers, inclusive ends)
HORIZON = 28
TRAIN_END = 1857   #d_1    .. d_1857  -> up to 28 Feb 2016
VAL_END = 1885     #d_1858 .. d_1885  -> 29 Feb - 27 Mar 2016 (tuning)
CAL_END = 1913     #d_1886 .. d_1913  -> 28 Mar - 24 Apr 2016 (conformal calibration)
TEST_END = 1941    #d_1914 .. d_1941  -> 25 Apr - 22 May 2016 (final test, opened once)

#Quantiles every model must output (5th to 95th percentile)
QUANTILES = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
SEEDS = [0, 1]