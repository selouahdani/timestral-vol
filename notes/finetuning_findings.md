# Timestral-5M fine-tuning: findings

Results from `notebooks/03_finetuning.ipynb` run on Colab (CPU runtime, so
fp32, no autocast). Same test set as notebooks 01/02: 10 tickers, 238
origins each, 2022-01-03 .. 2026-09-24, H=30, step=5. The extra breakdowns
below were computed from `results/forecasts_all.csv` and the two
`history.json` files.

## Training

| lr | best step | best val QLIKE | zero-shot val QLIKE | stopped at |
|---|---|---|---|---|
| 1e-5 | 250 | 0.5539 | 0.6019 | 1250 (early stop) |
| 3e-5 | 250 | **0.5526** (selected) | 0.6019 | 1250 (early stop) |

lr 3e-5, validation curve:

| step | train pinball | val pinball | val QLIKE |
|---|---|---|---|
| 0 | -- | 0.1067 | 0.6019 |
| 250 | 0.0779 | 0.1064 | 0.5526 |
| 500 | 0.0695 | 0.1112 | 0.6053 |
| 750 | 0.0631 | 0.1167 | 0.7164 |
| 1000 | 0.0561 | 0.1209 | 0.7424 |
| 1250 | 0.0523 | 0.1224 | 0.8201 |

Overfits after ~250 steps (~8k windows, a third of an epoch). At the
selected step, val pinball barely moved (-0.3%) while val QLIKE moved -8%:
the gain is a level shift, not a better distribution.

## Test set (pooled)

| model | QLIKE | log bias | 10-90% coverage |
|---|---|---|---|
| garch | 0.1507 | +0.119 | -- |
| har | **0.1160** | +0.155 | -- |
| ts5m_mean_nosym (zero-shot) | 0.1441 | +0.130 | 0.777 |
| ts5m_ft_mean | 0.1480 | +0.065 | 0.778 |
| ts209m_mean | 0.1423 | +0.181 | 0.786 |

DM (pooled, lag 5), `ts5m_ft_mean` vs:
- zero-shot nosym: mean diff +0.0039, **p = 0.67** (no improvement)
- HAR: mean diff +0.0320, **p = 0.020** (HAR still significantly better)
- GARCH: mean diff -0.0027, p = 0.68

## Where the difference comes from

QLIKE by year:

| year | har | zero-shot | fine-tuned |
|---|---|---|---|
| 2022 | 0.0822 | 0.1010 | 0.1311 |
| 2023 | 0.0832 | 0.0819 | 0.0905 |
| 2024 | 0.0880 | 0.0852 | 0.0788 |
| 2025 | 0.2055 | 0.2856 | 0.2840 |
| 2026 | 0.1237 | 0.1759 | 0.1585 |

QLIKE and log bias by realized-vol regime (percentile of realized_var
within each ticker's test period):

| regime | har | zero-shot | fine-tuned | log bias zero-shot | log bias fine-tuned |
|---|---|---|---|---|---|
| low (bottom 40%) | 0.1130 | 0.1097 | 0.1098 | +0.376 | +0.421 |
| mid (40-80%) | 0.0690 | 0.0911 | 0.0618 | +0.093 | -0.001 |
| high (top 20%) | 0.2147 | 0.3171 | 0.3939 | -0.285 | -0.511 |

Contribution to the pooled fine-tuned minus zero-shot difference (+0.0039):
mid regime -0.0117, high regime +0.0155. By year, 2022 alone is +0.0065.

Fine-tuning lowered the forecasts. That pays off in calm and middle periods
and costs more in high-vol periods, because QLIKE punishes under-forecasting
much harder than over-forecasting.

QLIKE after removing each model's overall level (best single scale factor,
fitted on the test set, so diagnostic only):

| model | rescaled QLIKE | corr(log f, log realized) |
|---|---|---|
| har | 0.1152 | 0.852 |
| zero-shot | 0.1440 | 0.818 |
| fine-tuned | 0.1447 | 0.818 |

Fine-tuning changed the level, not how well the forecast tracks volatility.
HAR's edge is tracking, not level.

## Calibration

| model | inside | below q10 | above q90 | band width log(q90/q10) |
|---|---|---|---|---|
| zero-shot | 0.777 | 0.097 | 0.126 | 1.147 |
| fine-tuned | 0.778 | 0.071 | 0.150 | 1.117 |

Overall coverage is still on target, but misses became one-sided (more
realized values above the band). Coverage in 2022: 86% -> 72%.

## Next ideas

- Much lower lr and evaluation every 25-50 steps (the optimum is <= 250 steps).
- Freeze the backbone, train only the quantile head.
- No fine-tuning at all: recalibrate the zero-shot level on validation data.
- Windows overlap heavily (stride 1, 1024 context, 30-day target), so there
  are far fewer independent examples than the 24k window count suggests.
