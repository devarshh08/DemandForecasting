# Probabilistic demand forecasting for a Walmart store

Forecasts the daily sales of 1,437 food products 28 days ahead, checks that the forecast ranges can be trusted, and turns them into stock orders with a cost in dollars.

**Live dashboard:** https://devarshdemandforecasting.streamlit.app/



## The main results

Test period: 28 days the models never saw (25 April to 22 May 2016).

| Model | Trained on this store? | MAE (units) | Pinball loss | Coverage of the 90% range | Order cost | Saved vs naive |
|---|---|---|---|---|---|---|
| **Chronos-3 + covariates** | No (pretrained) | **1.535** | **0.528** | 96.7% | **$38,314** | **17.0%** |
| Chronos-3 | No (pretrained) | 1.551 | 0.540 | 96.3% | $39,074 | 15.3% |
| PatchTST | Yes | 1.582 | 0.548 | 91.9% | $39,233 | 15.0% |
| Chronos-2 + covariates | No (pretrained) | 1.591 | 0.550 | 88.9% | $39,360 | 14.7% |
| Chronos-2 | No (pretrained) | 1.601 | 0.554 | 89.5% | $39,478 | 14.5% |
| LightGBM | Yes | 1.645 | 0.566 | 94.7% | $40,155 | 13.0% |
| Seasonal naive | No (a rule) | 2.007 | 0.700 | 91.5% | $46,155 | – |

MAE and pinball are for the raw forecasts. Coverage and cost are after calibration. PatchTST and LightGBM are averages over two seeds.

1. **A pretrained model won without any training on this store.** Its pinball loss is 6.7% lower than LightGBM's (95% interval: 5.1% to 8.3%).
2. **Using the forecast well matters more than choosing between good models.** Ordering the 80th percentile instead of the middle forecast cuts cost by 25-28%. Moving from LightGBM to the best model cuts it by 4.6%.
3. **LightGBM loses mostly in the first week.** Its newest sales are 28 days old by design, while the other models see yesterday. PatchTST leads it by 6.4% in week 1 and only 1.2% in week 4.

## The question

On real retail data, which works best: gradient boosting, a transformer trained from scratch, or a pretrained foundation model used with no training? They are judged on accuracy, honest ranges and stock cost, not accuracy alone.

## Data

[M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) (Walmart, 2011 to 2016). This project uses store CA_3 and the FOODS category: the most units sold of any store and category, and still a mix of fast and slow sellers. 75% of the products are intermittent or lumpy, meaning they sell only now and then.

## How it works

```mermaid
flowchart LR
    A[M5 data<br>1 store, 1,437 products] --> B[Split by time<br>train, validation,<br>calibration, test]
    B --> C[Forecast<br>28 days x 11 quantiles]
    C --> D[Conformal calibration<br>make the ranges honest]
    D --> E[Newsvendor rule<br>choose the order]
    E --> F[Cost in dollars<br>and dashboard]
```

- **Split by time:** train up to 28 Feb 2016, then three 28-day blocks for validation, calibration and test. The test block was opened once, after every model was final.
- **Models:** seasonal naive; LightGBM (11 quantile models on lags, prices, SNAP days and events); PatchTST written in PyTorch (112 days of history, 16-day patches); Chronos-2 and Chronos-3, zero-shot, with and without covariates (price, SNAP days, events).
- **Calibration:** each quantile is shifted by the amount it was off in the calibration block, separately for each kind of demand. It raised Chronos-2's coverage from 87.8% to 89.5%, and from 85.6% to 88.9% with covariates.
- **Orders:** a missed sale is assumed to cost 40% of the price and a leftover unit 10%, so the best order is the 80th percentile of the forecast.
- **Tests:** 12 tests cover the split, the metrics, leakage from the future, calibration and the cost calculation.


## What didn't work, or surprised me

- **LightGBM and PatchTST tied on validation** (pinball 0.580 each). The gap was no bigger than the gap between two seeds.
- **A brand-new product broke the baseline.** FOODS_3_595 had only 16 days of history, so some of its ranges came out empty. It now reuses its errors from shorter gaps.
- **Calibration did nothing for Chronos-3.** It predicts only whole numbers, and the low end of most ranges is 0, so its 97% coverage can't be tightened to 90%.

## Limitations

- One store, one category and one test month. The order of the close models could change in another month.
- M5 is a public dataset, so the Chronos models may have seen it during pretraining.
- The 40% and 10% costs are assumptions, not Walmart's. The dashboard has sliders to change them.
- Each day stands alone: leftover stock isn't carried over.
- Recorded sales can be lower than true demand when a product ran out.

## Run it yourself

1. Download the M5 data from Kaggle and put `sales_train_evaluation.csv`, `calendar.csv` and `sell_prices.csv` in `data/raw/`.
2. Install and build the data (Python 3.11 or newer):

```
pip install -r requirements.txt
python -m src.data
```

3. Run `notebooks/02_explore.ipynb`, which saves the demand types.
4. Run the models. PatchTST and Chronos need a GPU; free Google Colab works.

```
python -m src.seasonal_naive
python -m src.lightgbm_model
python -m src.patchtst                      # pip install torch
python -m src.chronos_model chronos-2       # pip install "chronos-forecasting>=3.0"
python -m src.chronos_model chronos-3-base
```

5. Compare, calibrate, simulate and open the dashboard:

```
python -m src.compare test
python -m src.calibrate
python -m src.inventory
python -m src.build_app_data
streamlit run app/dashboard.py
```

The saved forecasts are in `results/`, so the dashboard works without running any model. Run the tests with `python -m pytest`.

## What I'd do next

- Give LightGBM a separate model for each forecast week, so week 1 can use last week's sales.
- Test on several months, not one.
- Carry leftover stock from one day to the next in the cost simulation.

## More detail

[docs/documentation.md](docs/documentation.md) walks through every step and decision.
