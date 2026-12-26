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
- zero_share == 0 : marks each day as true(sold nothing) or false. Taking the mean of those gives the zero days.
For ex. a product sold on 212 of 365 days has 153 zero days. 153/365 = 0.42.
