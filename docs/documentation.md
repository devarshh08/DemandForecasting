## We first started with checking the data as step 0.
The 00_check_data.ipynb loads the three files and checks if they are complete.
- sales: 30,490 rows (one per product in each store) × 1,947 columns (6 ID columns plus 1,941 days).
- calendar: 1,969 dates, with weekday, events and SNAP flags.
- prices: 6.8 million rows of weekly prices.

## Next was a look at the data, to choose what to model
The 01_subset.ipynb
1. Pick the columns : it lists every day column and keeps the last 365, so you judge each store on the most recent data.
2. Scoring each product : this adds two new columns to the 30,490 row table:
- units adds each product's sales across the 365 days
- zero_share (sales== 0) : marks each day as true(sold nothing) or false. Taking the mean of those gives the zero days.
For ex. a product sold on 212 of 365 days has 153 zero days. 153/365 = 0.42.
3. Grouping by store and category : this collapses the 30, 490 products into 30 rows, 10 stores x 3 categories.
For each one:
- series: how many products it has
- units: their total sales
- zero_share: the average product's share of zero days
4. Sort and show puts the busiest slices first and .head(12) shows the top 12. For example a retail chain's head office deciding where to pilot a new ordering system. They list every branch and department, then note each one's sales and how many products sit unsold on a typical day. Then they pick the busiest department with a healthy mix of fast and slow sellers.

## Choosing the subset and test split
We picked store CA_3 and the FOODS category: 1,437 products, the most units sold last year (1.44 million) and the lowest share of zero days (0.42). Food is also the category where SNAP days matter.

SNAP days come from the calendar's snap_CA column (the 1st to 10th of each month). We considered treating the 1st to 15th as SNAP days and rejected it: days 11-15 sell less than real SNAP days.

Horizon: 28 days. The split is by time, never random:
- train: d_1 to d_1857 (up to 28 Feb 2016)
- validation: d_1858 to d_1885, for tuning
- calibration: d_1886 to d_1913, for conformal calibration
- test: d_1914 to d_1941, opened once at the end

src/config.py keeps all settings in one place. src/data.py builds the long table:
1. keeps CA_3 FOODS and turns the wide table (one column per day) into a long one (one row per product per day) with melt
2. joins the calendar (date, events, SNAP) on the day number
3. joins weekly prices on item and Walmart week
4. drops days before a product was on sale (no price yet)
5. labels each row train, val, cal or test

Result: 2,258,036 rows for 1,437 products; 40,236 rows (1,437 x 28) in each of val, cal and test; 40.9% of days have zero sales.

## Exploring the data (training period only)
02_explore.ipynb looks at the training period only, so nothing from the test period shapes our choices.

1. Weekly rhythm (store total, March 2014 onwards, 1.00 = an average day):
   - Sunday 1.22 and Saturday 1.13, the busiest days
   - Monday 1.01, Tuesday 0.93, Wednesday 0.90, Thursday 0.88 (the low point), Friday 0.93
   - Weekday will be a key feature.

2. SNAP days and events:
   - SNAP days lift food sales by 11.9%.
   - Event days compared with normal days: Sporting 1.09, Cultural 1.05, Religious 0.98, National 0.88.
   - National holidays pull sales down because the store is closed on Christmas.
   - SNAP and events are known in advance, so the models can use them as known-future inputs.

3. Demand types (Syntetos-Boylan, last 365 training days):
   - intermittent 53%, lumpy 22%, smooth 20%, erratic 6%
   - ADI = average days between sales; CV² = how much the size of each sale varies. Cut-offs: ADI 1.32, CV² 0.49.
   - Smooth sells most days in similar amounts; erratic sells most days in very different amounts; intermittent sells now and then in similar amounts; lumpy sells now and then in very different amounts.
   - Three in four products sell irregularly, so an overall average would hide where models fail. We will compare models by demand type. The classes are saved to data/processed/segments.csv.

## Metrics and tests
src/metrics.py holds the scoring code, written before any model so that every model is judged in the same way.
- MAE: average miss of the median forecast, in units
- RMSSE: each product's error divided by its normal day-to-day movement in training, then averaged over products, so big sellers don't dominate
- Pinball loss: quality of all 11 quantiles together. For the 90th percentile, forecasting too low costs 9 times more than forecasting too high
- Coverage: share of real sales inside the 5th-95th percentile range (target: 90%)
- Width: average size of that range. Read it with coverage, because a very wide range always covers

tests/test_split_and_metrics.py has 7 tests: the split blocks are 28 days each and in time order, and each metric matches an answer worked out by hand. Run with: python -m pytest

## Seasonal naive baseline
src/seasonal_naive.py copies the last known week four times to forecast 28 days. The range comes from each product's own errors over the past year when copying sales that are 7, 14, 21 or 28 days old. Negative values are clipped to 0.

Each block (validation, calibration, test) is forecast using only the days before it. src/evaluate.py saves every model's forecasts in the same format and scores them.

Validation scores: MAE 2.159, RMSSE 0.941, pinball 0.766, coverage 91.3%, width 7.34. Coverage is close to 90%, but the ranges are wide. Pinball 0.766 is the main number to beat.

Problem found: FOODS_3_595 had only 16 days of history, so it had no errors at 21 and 28 days. We reuse its shorter-gap errors.

## LightGBM
src/features.py builds the clues: sales 28 to 56 days ago, averages over 7, 28 and 91 days, how much sales move, share of zero days, weekday, day of month, month, SNAP, events and price. Every sales feature is at least 28 days old. tests/test_features.py proves that changing future sales changes no feature.

src/lightgbm_model.py trains one model per quantile (11) with 2 seeds, on the last two training years, without Christmas closures. Early stopping on validation picks the number of trees.

Validation scores: MAE 1.66, RMSSE 0.742, pinball 0.579 (seasonal naive: 0.766, so about 24% better), coverage 94%. The two seeds differ by only 0.001 in pinball, so the improvement is real.

Coverage is above 90% because the low end of most ranges is 0 and sales cannot go below it, so almost all misses are at the top.

## PatchTST
src/patchtst.py is a small transformer (1.1 million parameters) trained on a Google Colab GPU. It reads the last 112 days of one product's sales, scales them by that product's own average and spread, cuts them into 13 overlapping patches of 16 days, and uses a 3-layer transformer encoder to compare the patches. It predicts 28 days x 11 quantiles in one go. It sees only past sales: no prices, SNAP days or events.

Training uses random windows from the last three training years, pinball loss, and early stopping on validation. Two seeds.

Validation scores (seed 0 / seed 1): MAE 1.667 / 1.654, RMSSE 0.739 / 0.735, pinball 0.580 / 0.579, coverage 93.2% / 90.2%, width 6.92 / 6.63.

Reading: it ties with LightGBM (pinball 0.579 / 0.580). The gap between the models is no bigger than the gap between seeds. By demand type, LightGBM is better on intermittent products (0.395 vs 0.406) and PatchTST is slightly better on smooth, erratic and lumpy ones. PatchTST's coverage changes more between seeds.

## Chronos (zero-shot)
src/chronos_model.py uses Amazon's pretrained Chronos models with no training on our data. It reads up to 1,024 days of each product's history. Each model runs twice: sales only, then with price, SNAP and event type, which are known in advance. We ran Chronos-2 and the newer Chronos-3 (base) on Colab.

Validation pinball: Chronos-3 with covariates 0.551, Chronos-3 0.568, Chronos-2 with covariates 0.570, Chronos-2 0.580 (LightGBM and PatchTST: 0.580).

Caveat: M5 is public, so these models may have seen it during pretraining.

## Comparing all models
src/compare.py scores every model on the same rows, averages over seeds, splits the results by demand type, and checks each gap against LightGBM by redrawing the products 2,000 times (bootstrap). The test set was opened here for the first time, and no model is changed after this.

Test pinball (gap vs LightGBM):
- Chronos-3 with covariates 0.528 (-6.7%)
- Chronos-3 0.540 (-4.6%)
- PatchTST 0.548 (-3.2%)
- Chronos-2 with covariates 0.550 (-2.8%)
- Chronos-2 0.554 (-2.1%, not clearly real)
- LightGBM 0.566
- Seasonal naive 0.700 (+23.8%)

Why LightGBM falls behind: its newest sales are 28 days old, while the others see yesterday. PatchTST leads it by 6.4% in week 1 but only 1.2% in week 4.

Coverage on test is not yet honest: Chronos-3 with covariates 96.7% (too wide), Chronos-2 with covariates 85.6% (too narrow). Step 9 corrects this.

Limits: one test month, and possible overlap between M5 and Chronos' pretraining data.

## Conformal calibration
src/calibrate.py checks whether the ranges are honest and corrects them. On the calibration block it measures how far off each quantile was, separately for each demand type, then shifts the test forecasts by that amount. The method was chosen without looking at the test set. tests/test_calibrate.py proves that it repairs a range that is far too narrow.

Test coverage before and after (target 90%):
- Chronos-2: 87.8% to 89.5%
- Chronos-2 with covariates: 85.6% to 88.9%
- PatchTST: 91.9%, no change
- Seasonal naive: 91.6% to 91.5%
- LightGBM: 94.8% to 94.7%
- Chronos-3: 96.3%, no change
- Chronos-3 with covariates: 96.7%, no change

Pinball loss barely changes, so accuracy is not harmed.

Why some models stay above 90%: the low end of most ranges is 0 and sales cannot go below 0, so almost nothing can miss on that side. What matters is the share above the range (target 5%): LightGBM 4.9%, PatchTST 5.2%, Chronos-2 with covariates 5.2%. Chronos-3 (3.0% to 3.4%) predicts only whole numbers, so its ranges can only move in whole units.

## Inventory cost
src/inventory.py turns each calibrated forecast into a daily order and works out what it would have cost. Assumptions: a missed sale costs 40% of the price, a leftover unit costs 10%. The newsvendor rule says to order the quantile 0.40 / (0.40 + 0.10) = 0.80. Orders are rounded to whole units.

Cost over the 28 test days (saving vs seasonal naive):
- Chronos-3 with covariates: $38,314 (17.0%)
- Chronos-3: $39,074 (15.3%)
- PatchTST: $39,233 (15.0%)
- Chronos-2 with covariates: $39,360 (14.7%)
- Chronos-2: $39,478 (14.5%)
- LightGBM: $40,155 (13.0%)
- Seasonal naive: $46,155

Main finding: ordering the 80th percentile instead of the median saves 25-28% for every model that beats the baseline. Moving from LightGBM to the best model saves 4.6%. Using the forecast well matters more than choosing between good models.

Chronos-3 with covariates is also cheapest when the shortage-to-holding cost ratio is 1:1 or 9:1. It is the only model clearly cheaper than LightGBM (95% interval: 1.6% to 7.3%).

Limits: the costs are assumed, no stock is carried over between days, and sales can be lower than true demand when a product ran out.

## Dashboard
app/dashboard.py is a Streamlit app with five pages. It only reads saved results and runs no models, so it loads quickly and always matches the numbers in this document.
- Overview: which model to trust
- Product explorer: what to expect for one product, with its 90% range
- Model comparison: which gaps are real, and which model suits which kind of product
- Calibration: whether the ranges can be trusted, before and after conformal calibration
- Inventory what-if: sliders for the two costs, the best quantile to order, and an order list to download

src/build_app_data.py saves the small file of history and prices that the online version needs, because data/processed is not on GitHub.

Live link: (add after deploying)