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