# timestral-vol

**Can a time-series foundation model forecast volatility as well as the classic econometric models, and does a small fine-tune help?**

This project benchmarks [Timestral](https://github.com/mistralai/timestral), Mistral's open-weights time-series foundation model, against GARCH and HAR for forecasting the average variance of the next 30 trading days, on 10 liquid assets over a 2022–2026 out-of-sample period. It then fine-tunes the 5M-parameter model in PyTorch and diagnoses what fine-tuning actually changed.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MachaGotJuice/timestral-vol/blob/main/notebooks/00_setup_colab.ipynb)

## TL;DR

| Model | Test QLIKE ↓ | 10–90% coverage (target 80%) |
|---|---|---|
| **HAR (log, direct 30-day)** | **0.116** | – |
| Timestral-209M, zero-shot | 0.142 | 0.786 |
| Timestral-5M, zero-shot | 0.144 | 0.777 |
| Timestral-5M, fine-tuned | 0.148 | 0.778 |
| GARCH(1,1)-t, scale-adjusted | 0.151 | – |

- **Zero-shot Timestral matches GARCH** (no significant difference) and produces well-calibrated prediction intervals, with no training at all.
- **HAR remains significantly better** than every Timestral variant (Diebold-Mariano, pooled: p = 0.008 zero-shot, p = 0.020 fine-tuned).
- **Fine-tuning did not help** (vs zero-shot: p = 0.67). It overfits after ~250 steps and only **shifts the level** of the forecasts; it does not improve how well they track volatility. HAR's edge is tracking, not level.

### Interactive results

Scrub through the 238 SPY test dates and see, at each one, what every model saw and what it predicted for the next 30 days: **[open the interactive page](https://machagotjuice.github.io/timestral-vol/)**.

[![Interactive results page](docs/figures/interactive_preview.png)](https://machagotjuice.github.io/timestral-vol/)

## Motivation

Volatility forecasts drive position sizing, risk limits (VaR) and option pricing. The standard tools are small parametric models (GARCH, HAR) that encode the known structure of volatility: clustering, persistence, mean reversion. Foundation models like Timestral are pretrained on large multi-domain corpora and forecast any series zero-shot. The question is whether that generic knowledge transfers to a domain where strong, cheap, interpretable baselines already exist, and whether light fine-tuning closes the gap.

## Data & target

- **Assets:** SPY, QQQ, IWM, EFA, TLT, GLD, AAPL, MSFT, JPM, XOM; daily OHLC from Yahoo Finance since 2005.
- **Daily variance proxy:** Garman-Klass estimator from open/high/low/close, much less noisy than squared returns.
- **Target:** at forecast date *t*, the mean Garman-Klass variance over the next 30 trading days (*t*+1 … *t*+30).
- **Model input:** `y_t = log(mean daily variance over the past 30 days)`. Forecasting `y` 30 steps ahead is exactly forecasting the log of the target, using only past data.
- **Split (chronological):** train ≤ 2018, validation 2019–2021, test 2022-01 → 2026-09. Test forecasts are made every 5 trading days (238 dates × 10 assets = 2,380 forecasts per model).

![Target definition](docs/figures/target_definition.png)

## Models

- **GARCH(1,1), Student-t:** fitted on close-to-close returns over a rolling 1,000-day window, refitted at every forecast date. GARCH sees overnight gaps that Garman-Klass does not, so its forecast is rescaled by the ratio of the two variance measures over the same past window (QLIKE 0.299 → 0.151).
- **HAR:** linear regression of the log 30-day-ahead variance on log daily, weekly and monthly averages, trained only on targets fully observed at the forecast date, with a log-normal bias correction.
- **Timestral zero-shot:** 5M and 209M models, 1,024-day context. The point forecast is the mean variance obtained by integrating the 21 predicted quantiles.
- **Timestral fine-tuned:** full fine-tuning of the 5M model with a pinball (quantile) loss in log space, AdamW, early stopping on validation QLIKE. `forecast()` runs without gradients, so training uses the model's internal forward pass under `torch.enable_grad()`, verified by tests (equivalence with `forecast()`, non-zero gradients, overfitting a single batch).

## Evaluation

- **QLIKE** (`r − ln r − 1`, with `r = realized / forecast`) is the main loss. It ranks forecasts correctly even with a noisy variance proxy, depends only on the forecast/realized ratio (so calm and crisis periods and different assets are comparable), and penalizes under-forecasting more than over-forecasting, as in risk management.
- **Diebold-Mariano tests** with Newey-West variance (lag 5, since 30-day windows sampled every 5 days overlap) check whether loss differences are significant.
- **Calibration:** share of realized values inside the predicted 10–90% band.
- **No lookahead:** every input is dated at or before the forecast date; split boundaries and target alignment are enforced by assertions and unit tests.

## Results

### Zero-shot

Zero-shot Timestral lands between the two baselines: it ties GARCH (p = 0.12) and loses to HAR (pooled p = 0.008). Model size barely matters (5M ≈ 209M). Its intervals are very well calibrated (77.7–78.6% inside the 10–90% band). Feeding it the smoothed 30-day series rather than raw daily variance is essential: the daily-input variant gives a similar point forecast but intervals that are far too wide (95% coverage).

### Fine-tuning

![Fine-tuning curves](docs/figures/finetuning_curves.png)

The best validation score comes at step 250 (about a third of an epoch); the model overfits afterwards. On the test set, fine-tuning does not beat zero-shot (QLIKE 0.148 vs 0.144, p = 0.67).

**What fine-tuning changed:**

| Volatility regime | HAR | Zero-shot | Fine-tuned |
|---|---|---|---|
| Low (bottom 40%) | 0.113 | 0.110 | 0.110 |
| Mid (40–80%) | 0.069 | 0.091 | **0.062** |
| High (top 20%) | **0.215** | 0.317 | 0.394 |

Fine-tuning lowered the forecasts (log bias +0.130 → +0.065). That helps in calm and mid-volatility periods but costs more in high-volatility periods, because QLIKE punishes under-forecasting more heavily. After removing each model's overall level, zero-shot and fine-tuned score the same (rescaled QLIKE 0.144 vs 0.145, identical correlation with realized variance of 0.818), while HAR keeps its lead (0.115, correlation 0.852). **Fine-tuning changed the level, not the tracking**, and tracking is where HAR wins.

Overall calibration stays on target after fine-tuning (77.8%), but misses become one-sided: more realized values land above the band (12.6% → 15.0%).

### Takeaways

1. **The input representation matters more than the model:** smoothed log variance turns a noisy, unstable forecast into a calibrated one.
2. **A 4-coefficient linear model (HAR) still beats a pretrained transformer** on this task, because it encodes exactly the structure volatility has.
3. **Light fine-tuning on 10 correlated series mostly recalibrates the level.** A simple level recalibration on validation data would likely achieve the same.

## Limitations

- **Possible pretraining leakage:** Timestral was released on 2026-10-15 and the whole test period precedes it, so the model may have seen this price history during pretraining. Notably, it still does not beat HAR.
- **Small fine-tuning set:** 10 correlated assets and overlapping windows give far fewer independent examples than the ~24k window count suggests, and only a handful of distinct volatility episodes before 2019.
- **Noisy target:** Garman-Klass ignores overnight gaps; intraday realized variance would be a better target.
- **One horizon (30 days), one fine-tuned model size (5M), one fine-tuning recipe.**

## Next steps

- Evaluate on a post-release window (forecasts made after 2026-10-15).
- Finer early stopping (evaluate every 25–50 steps), or train only the quantile head.
- Compare fine-tuning with a simple level recalibration of the zero-shot forecasts.
- Fine-tune on a broader panel (50–100 assets) and test on assets excluded from training.

## How to run

**Colab (GPU, torch + Timestral):** open `notebooks/00_setup_colab.ipynb` with the badge above, select `Runtime > Change runtime type > T4 GPU` and run all cells. It mounts Google Drive for caches and checkpoints, installs the pinned dependencies and runs a smoke test.

**Local (no GPU, no torch):** data, baselines, metrics and tests.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pytest
```

## Repository structure

```
src/
  data.py              # download, Garman-Klass, 30-day target, splits
  baselines.py         # GARCH(1,1)-t with scale adjustment, HAR
  timestral_utils.py   # zero-shot quantiles, differentiable forward pass
  finetune.py          # training windows, pinball loss, training loop
  metrics.py           # QLIKE, Diebold-Mariano
  evaluation.py        # shared comparison tables
notebooks/
  00_setup_colab.ipynb         # environment + smoke test
  00_garch_warmup.ipynb        # Timestral vs GARCH oracle on simulated data
  01_data_and_baselines.ipynb  # data, target, GARCH and HAR
  02_zero_shot.ipynb           # Timestral zero-shot
  03_finetuning.ipynb          # fine-tuning and diagnosis
docs/                  # interactive results page (GitHub Pages) and README figures
notes/                 # detailed findings for notebooks 02 and 03
tests/                 # unit tests (no-lookahead checks, metrics, fine-tuning)
```
