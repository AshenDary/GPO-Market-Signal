# Structural Value Model Validation Case Study

Run this case study offline from `item-market-signals`:

```bash
python scripts/run_value_model_case_study.py
```

The command reads the committed `outputs/feature_matrix_master.csv` and prints
a Markdown report. It writes no files and makes no network request. The report
records the matrix path, its SHA-256 digest, its row count and source
`generated_at` range, and the fixed random state. The saved matrix does not
record its exact gpovalues or tier snapshot filenames, so the report marks
those as unavailable rather than inferring them from the latest files. To
inspect a different saved matrix, pass `--feature-matrix path/to/matrix.csv`;
the report identifies that input separately.

## Continuous Integration

The offline Python workflow runs this command after the test suite for pull
requests and pushes to `main`, using the committed feature matrix and no live
data. It prints the report in the job log and uploads it as the
`value-model-validation-report` artifact, retained for seven days. CI caches
Python dependencies only; it recomputes the model and report on every run.
Model metrics are reported for review and are not compared against
performance thresholds.

## Temporal Backtest

Run the separate expanding-window evaluation against dated raw snapshots:

```bash
python scripts/run_temporal_value_backtest.py
```

For every evaluation date, the backtest rebuilds that date's feature state
using the latest tier-reference snapshot available on or before that date.
It trains on eligible item-date rows strictly earlier than the evaluation
date and tests only on eligible rows from that later date. It evaluates the
first available snapshot in each calendar month after the initial month,
recording training/test counts, selected model, log-scale metrics, and
value-unit errors. Windows with insufficient history or too few evaluation
rows remain visible with explicit statuses.

The output labels actual targets as observed gpovalues published estimates
and predictions as model-derived values. It does not use future features to
construct past states or claim realized market outcomes. CI runs the command
offline and uploads its report as the `temporal-value-backtest-report`
artifact for seven days.

## What Is Validated

The runner calls the same `value_regression.py` functions as Model Insights.
Training uses gpovalues rows with medium or high confidence and a positive
numeric published `value`. The target is `log(value)`. The current model code
uses one deterministic random approximately 60/20/20 fit/selection/final-test
split with random state 42 (at least nine eligible rows are required; the
default training minimum remains 30). The baseline is
`LinearRegression`. A 300-tree `RandomForestRegressor` with at least three
samples per leaf is considered when the linear selection log-scale R2 is below
0.25 or its predictions fail the numerical stability guard. The forest is
selected when the linear model is unstable or, in the weak-fit case, its
selection R2 improves by at least 0.10. The guard inspects observed development
rows, including noneligible rows, but excludes the final test partition. The
generated report shows both candidates' selection metrics and final test metrics
separately. Selection scores guide the choice; they are not unbiased holdout
estimates.

The **final test** table reports log-scale R2 and MAE, plus MAE and median
absolute error after converting predictions back to value units. Those metrics
are calculated once, after model selection and before the selected model is
refit on all eligible rows. The linear baseline's final test score is shown only
for context; it cannot change the chosen model. The **in-sample structural residual**
examples use that refit. They are diagnostics of structural fit, not a second
held-out evaluation.
The runner selects the largest positive residual, largest negative residual,
and residual nearest zero by a stated deterministic rule with item-label
tie-breaking. The residual is `log(observed gpovalues value) -
log(model-derived prediction)`.

Feature importance describes the selected model. Linear coefficients act on
the log target; forest importances describe relative split importance. When a
forest is selected, the runner uses the existing TreeExplainer and prints one
SHAP example. Its base value plus all contributions is checked against the
raw `log(value)` prediction. SHAP contributions are log-space values, not
currency deltas.

## Interpretation Limits

This case study uses one item-level random split and is not a time-based
validation or repeated-split stability estimate. The separate temporal
backtest reduces future-state leakage but still uses repeated published
item-date observations, sparse monthly test dates, and one evolving data
source; it is not a trade simulation or a guarantee of future performance.
Small selection/test partitions are noisy, and duplicate identities or shared
market context could limit generalization. The structural feature set is
limited, and results change when snapshot history changes. An observed
gpovalues value is a published estimate; a model prediction is model-derived;
a residual is a diagnostic. None of these establishes a future price, a
completed trade, or realized profit. Reports calculate examples and metrics
from their inputs rather than freezing older performance claims.
