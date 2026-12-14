# QRT Asset Allocation Performance Forecasting

My solution to the [Challenge Data](https://challengedata.ens.fr/challenges/167) competition *Asset Allocation Performance forecasting* by Qube Research & Technologies (QRT).

**Task.** Each row is a (date, allocation) pair: a systematic portfolio rebalanced on that day, with its last 20 daily returns, 20 signed volumes, median turnover and an anonymised group. The goal is to predict the **sign of the allocation's next-day return**. The metric is accuracy.

## Results

| Model | Grouped CV (5 folds) | Public leaderboard |
|---|---|---|
| Always predict "up" (majority class) | 0.5072 | – |
| QRT benchmark (LightGBM regression) | 0.5217 ± 0.0022 | 0.5079 |
| **This solution** | **0.5248 ± 0.0022** | **0.5102** |

The solution beats the benchmark on all 5 CV folds and on the public leaderboard. Both models lose about 1.4 points between CV and the public test, which is consistent with a small and noisy public set.

## Approach

### 1. Validation first

- **Majority-class baseline.** 50.7% of next-day returns are positive, so 0.507 is the real bar, not 0.5.
- **Cross-validation grouped by date.** Allocations of the same day share the same market move, so their outcomes are correlated. A random split lets the model memorise the "mood of the day" and produces a fake signal. On a synthetic dataset with no signal at all, a random K-fold reported 0.55 to 0.61 accuracy, against 0.50 with a grouped K-fold. Test dates never appear in train, so the validation groups by `TS`.
- **Noise level.** With about 200 correlated allocations per date, the effective sample size is far below the row count. Differences smaller than about 0.3 points between models are treated as noise unless they hold fold by fold.

### 2. Mapping the signal before building features

The target was decomposed into three possible sources of predictability, and each one was measured with a per-date rank Information Coefficient (IC) and its t-statistic.

| Source | Finding |
|---|---|
| **Relative (cross-section)** | Strong 1-day momentum (`RET_1`: IC 0.062, t = 13.5), short reversal at lags 2–4 (t ≈ −3), medium-term momentum over lags 6–20 (t ≈ 6). Higher-turnover allocations show stronger 1-day momentum. |
| **Market direction** | Yesterday's average return predicts tomorrow's (corr 0.15, t = 7.4), but mostly after large moves: 59% up days after the top quintile, 46% after the bottom one. The effect differs across groups. |
| **Allocation identity** | Positive-day rates range from 38% to 66% across allocations, and a rule using this rate alone reaches 0.513. The effect is real but unstable across random date halves, so it needs shrinkage. |

### 3. What improved the model, and what did not

Every idea was tested as an ablation on the same folds.

| Change | Δ accuracy vs benchmark |
|---|---|
| Lag-structure features (reversal block, momentum block, vol-scaled returns, composite signal) | +0.00 |
| Market and group direction features | +0.00 |
| **Allocation hit rate, shrunk and out-of-fold encoded** | **+0.16** (5/5 folds) |
| **Binary classification objective instead of regression** | **+0.13** on top |
| Sample weights by \|return\| | −0.21 |

**Key lesson: a strong signal is not the same as new information.** The lag and market features have large ICs, but the benchmark already feeds the 20 raw returns and the daily market averages to a tree model, which learns those patterns by itself. The allocation encoding helps because it brings information from *other dates* that no single row contains.

**Train on what is scored.** Accuracy weights every row equally, so a classification objective fits the metric better than a regression dominated by a few extreme days. For the same reason, weighting by |return|, a key idea in Jane Street's profit-based competition, hurts here.

### 4. Allocation encoding without leakage

- Positive-day rate per allocation, shrunk towards the global rate: `(rate · n + global · k) / (n + k)` with `k = 200`.
- Train rows are encoded out-of-fold, by date, so no row sees its own label.
- Inside cross-validation the encoding is recomputed in every fold.
- Test rows use rates computed on the full training set.

## Repository structure

```
src/
  features.py      benchmark features (momentum, market averages, volatility)
  allocation.py    shrunk, out-of-fold allocation encoding
  cv.py            fold creation and majority-class baseline
  models.py        logistic, ridge and LightGBM cross-validation helpers
  train.py         grouped CV, then final fit and submission file
notebooks/
  01_eda.py        data checks and baseline
experiments.csv    log of every experiment: CV mean, std, folds won
```

The data belongs to QRT and is not included. Put `X_train.csv`, `y_train.csv` and `X_test.csv` in `data/`, then run:

```
python src/train.py
```

## Next steps

- **Reconstructing the date order.** Consecutive dates share 19 of their 20 historical returns. The values are not identical, because each row recomputes the history with the current day's weights, but they are highly correlated (median 0.98). Matching dates statistically across all allocations could recover the timeline, enabling longer histories and a purged time-series CV. Only past information would be used for prediction.
- Separate models for market direction and relative performance.
- Seed and model ensembling.
