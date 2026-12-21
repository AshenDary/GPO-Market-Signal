# item-market-signals

Item Market Signals is a market intelligence dashboard and evaluator for the
Grand Piece Online trading economy. It pulls community-solved values from
gpovalues.com, enriches them with curated tier/rarity context, preserves dated
snapshots, and turns the data into practical item lookup, trade comparison,
trend, historical signal evaluation, and model-diagnostic views.

The project is both a daily-use tool and a portfolio project. The guiding rule
is simple: observed market values are treated as observed values, model-derived
estimates are labeled as model-derived, and uncertainty is shown plainly.

## Features

- gpovalues.com API ingestion into dated `gpovalues_*.csv` snapshots
- curated tier/rarity JSON parsing into dated `tier_reference_*.csv` snapshots
- merged feature matrix using exact item-name match, then shortcut/alias match
- Typer CLI for quick fair-value and asking-price checks
- private local decision log for real buy/no-buy checks, actual resale
  outcomes, and read-only 14-day gpovalues marked outcomes
- Streamlit dashboard with:
  - **Start Here** - dashboard directory and signal explanations
  - **Overview** - coverage, confidence counts, tier/value scatter, most-traded items
  - **Item lookup** - one-item value, confidence band, asking-price verdict
  - **Trade Simulator** - compare items on both sides of a proposed trade
  - **Model Insights** - regression diagnostics, anomaly table, SHAP breakdowns
  - **Trend** - first-to-latest value movement plus the observed low/high
    prices and dates across snapshots
  - **Market Change Alerts** - latest-vs-previous snapshot review leads for
    value movement, demand-ratio movement, and `trade_count` activity changes
  - **Historical Signal Lab** - exploratory historical signal cohorts with
    same-date baselines and 14-day published-estimate outcomes
  - **Value List** - searchable full value catalog
- Structural value regression trained on medium/high-confidence rows for
  low-confidence and tier-only context
- SHAP TreeExplainer support for the selected RandomForestRegressor, shown as
  log-space relative feature contributions rather than fake currency deltas
- [reproducible value-model validation case study](MODEL_VALIDATION_CASE_STUDY.md)
- Offline tests using fixtures instead of live network calls
- read-only snapshot quality preflight before alert and historical analysis

## Setup

Python 3.11 is the supported runtime for local development and Streamlit Cloud.
On Windows, use `py -3.11` in place of `python3.11` in the setup command.

Most commands should be run from this project folder:

```bash
cd item-market-signals
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r ../requirements.txt
python -m pip install -e .
```

The editable install makes both `config` and `market_signals` importable from
the `src/` layout.

Run tests:

```bash
pytest
```

Tests are offline. Live gpovalues ingestion needs network access, but parser,
feature, trend, simulator, and model logic are tested against fixtures.

## Run the pipeline

Pull current gpovalues data:

```bash
python scripts/run_ingest_gpovalues.py
```

Parse the curated tier reference:

```bash
python scripts/run_ingest_tier.py
```

Merge the latest snapshots into the dashboard/CLI feature matrix:

```bash
python scripts/run_feature_build.py
```

Each ingestion run writes a dated snapshot instead of overwriting the previous
one. Trend views become more useful as snapshot history accumulates.
The Trend page keeps its first-to-latest percentage comparison and also shows
the lowest and highest observed values with their snapshot dates, so
intermediate price swings remain visible.

## Daily workflow failure alerts

The daily GitHub Actions ingestion workflow can send a Discord notification
when a run fails. Configure a repository Actions secret named
`DISCORD_WEBHOOK_URL` with the webhook URL in **Settings > Secrets and variables
> Actions**. Keep the webhook URL private; do not commit it to the repository.

The alert includes the workflow, job, ref, commit, and run URL. The notification
step runs only after a failure, and Discord mentions are disabled. If the
secret is missing or the webhook request fails, the workflow reports the
notification error in its logs.

## Use the CLI

```bash
python -m market_signals.evaluator.evaluate "Prestige Candy Cane"
python -m market_signals.evaluator.evaluate "Candy Cane" --asking-price 300000
```

Typer treats this as a single-command app, so there is no `check` subcommand in
the invocation.

## Private decision log

The decision log is local and private. It records real buy/no-buy decisions,
asking prices, snapshot-time gpovalues signals, and later actual resale
outcomes if you add them. The real CSV lives at
`data/decisions/decision_log.csv` and is ignored by Git; do not commit personal
trading decisions.

Log a buy or no-buy decision:

```bash
python scripts/run_decision_log.py log "Prestige Candy Cane" --asking-price 2900000 --decision buy --purchase-price 2850000
python scripts/run_decision_log.py log "Candy Cane" --asking-price 350000 --decision no-buy
```

Inspect or update the private log:

```bash
python scripts/run_decision_log.py list
python scripts/run_decision_log.py summary
python scripts/run_decision_log.py show <decision_id>
python scripts/run_decision_log.py marked-outcome <decision_id>
python scripts/run_decision_log.py record-resale <decision_id> --resale-price 3100000 --resale-date 2026-10-10
```

Resale fields are for actual completed sales only. Future marked gpovalues
values are separate fields and should not be described as realized profit.

The read-only `summary` command reports aggregate buy/no-buy and saved-verdict
counts, open bought positions, completed actual resales, and gross recorded
resale results where an ISO resale date and both purchase and resale prices are
valid and positive. A price without a valid resale date is counted as an
incomplete record, not a completed transaction.
Completed resales without a purchase price are counted but excluded from the
gross calculation with an explicit reason. It does not read `marked_value*`
fields or treat gpovalues published-estimate movement as an actual transaction.

The `marked-outcome` command is read-only. It calculates `decision_date + 14
days`, then uses the first available `gpovalues_YYYY-MM-DD.csv` snapshot on or
after that target date that contains exactly one saved item identity match. The
output reports the original gpovalues published estimate, the later published
estimate, percent change, target date, actual snapshot date, and days elapsed.
If the target date has not arrived it shows `pending`; if no later snapshot has
one unambiguous matching item, it shows `no later snapshot`. This is only a
change in gpovalues' published estimate, not profit and not evidence that a
trade was completed. Actual resale, when recorded, is displayed separately.

## Run the dashboard

```bash
streamlit run dashboard/app.py
```

Open the **Historical Signal Lab** page from the top navigation to evaluate
past snapshot signals. The page uses only `data/snapshots/gpovalues_*.csv`;
it does not read the private decision log and does not use the latest merged
feature matrix to reconstruct past rows.

The dashboard uses cached data/model loaders. If you run ingestion scripts while
the app is open, use the page `Refresh data` button. On hosted Streamlit Cloud,
dependency/runtime changes may require a manual app reboot after pushing.

Local launcher files are also included:

- `run_dashboard.command` for macOS
- `run_dashboard.bat` for Windows

## File structure

```text
item-market-signals/
  README.md
  CONTEXT.md
  ROADMAP.md
  SKILLS.md
  pyproject.toml
  dashboard/
    app.py
    pages/
      guide.py
      overview.py
      lookup.py
      simulator.py
      model_insights.py
      trend.py
      market_change_alerts.py
      historical_signal_lab.py
      value_list.py
    components/
      data.py
      layout.py
      styling.py
      views.py
    assets/strawhat_favicon.png
  data/
    decisions/decision_log.csv  # local/private, ignored by Git
    raw/gpo_market_dataset.json
    snapshots/
      gpovalues_*.csv
      tier_reference_*.csv
  outputs/
    feature_matrix_master.csv
  scripts/
    run_ingest_gpovalues.py
    run_ingest_tier.py
    run_feature_build.py
    run_decision_log.py
  src/
    config/settings.py
    market_signals/
      analysis/
        market_change_alerts.py
        historical_signal_lab.py
      decisions/
      ingest/
      features/
      models/
      evaluator/
      utils/
  tests/
    fixtures/
    test_*.py
```

## Data and model notes

gpovalues.com is the primary source for solved market values and confidence
bands. The tier JSON is structural context only; it does not replace observed
market prices.

The Market Change Alerts and Historical Signal Lab pages begin with a read-only
snapshot quality preflight. It reports missing calendar dates, row and identity
coverage, additions/removals versus the preceding available snapshot, ambiguous
identities, and separate missing/non-numeric/negative/zero/extreme counts for
`value`, `demand_ratio`, and `trade_count`. The extreme limits reuse the alert
guards: 100,000,000 value units, 50 demand-ratio points, and 1,000,000 activity
count units. These are inspection thresholds, not claims about market behavior.
Zero `value` is a concern because historical percentage comparisons require a
positive denominator; zero demand ratio and zero `trade_count` remain valid
nonnegative source values and are counted only for visibility. The preflight
does not modify data or gate either analysis, and item additions/removals are
coverage context rather than automatic errors. Empty files are flagged;
unreadable CSVs retain their date but have unknown counts. Coverage changes
after an unreadable date compare against the preceding readable snapshot.
An unreadable input can still prevent the underlying alert or lab analysis.

Market Change Alerts are daily review leads, not buy or sell recommendations.
They evaluate every item row in the latest `gpovalues_*.csv` snapshot against
the immediately previous available gpovalues snapshot. Item identity is the
gpovalues `slug` when present, falling back to `join_key` and then exact item
name. Duplicate current identities, duplicate comparison identities, missing
comparison items, missing identities, insufficient history, stale snapshots,
and invalid or extreme metric values are surfaced as explicit statuses instead
of being silently filled.

The page also shows market-wide published-value context for the latest-vs-
previous comparison window. That context counts items with one unambiguous row
in both snapshots and valid positive published values, then reports the median
percentage change plus how many comparable items rose, fell, or stayed flat. It
is a backdrop for interpreting item alerts and does not claim a cause for broad
movement.

The default alert rules are intentionally simple and shown on the dashboard:

- published value alert: absolute percent change of at least 25% and absolute
  value-unit change of at least 1,000
- demand-ratio alert: absolute demand-ratio movement of at least 1.00 point
- activity alert: `trade_count` movement of at least 50% and at least 100
  count units
- minimum history: at least three unambiguous snapshot dates for the item
- stale snapshot notice: latest snapshot is more than two days older than the
  report `as_of` date

`trade_count` is a gpovalues activity indicator and can decrease between
snapshots. Alert text must not describe it as daily trade volume or as a count
of new trades.

Historical Signal Lab is exploratory. For each evaluation snapshot it computes:

- prior 7-day published-value change percentage, requiring the same item in
  the snapshot exactly seven calendar days earlier
- prior 7-day demand-ratio change as `evaluation_demand_ratio - prior_demand_ratio`,
  only when both ratios are numeric
- the gpovalues confidence category on the evaluation date

The 14-day outcome target is `evaluation_date + 14 days`. By default, the
analysis uses the latest available gpovalues snapshot date as its `as_of` date,
so a report generated from the same files remains reproducible. It searches
from the target date through three days later and uses the first snapshot that
contains exactly one row for the same item identity. Item identity is the
gpovalues `slug` when present, falling back to `join_key` and then exact item
name. Targets after the `as_of` date are `pending`; targets that have arrived
but whose target-through-target-plus-three-day window is not complete are
`awaiting_window` unless a valid outcome has already been found. Completed
windows with missing snapshots, missing items, duplicate item identities,
invalid values, or zero values are surfaced as confirmed missing statuses
instead of being silently filled. Summaries compare each signal group with all
eligible item-date observations on the same evaluation dates.

The cohort-stability view keeps those item-date summaries and adds two
exploratory checks. The date-level check first takes the median ready outcome
for the signal group and same-date baseline on each shared date, then counts
positive, negative, and flat differences. The item-balanced check first
collapses repeated ready observations to one median outcome per item. Coverage
continues to count pending, awaiting-window, and confirmed-missing outcomes;
they are never converted to zero. A check is labeled `insufficient_data` when
it has fewer than two ready outcomes, fewer than two shared ready dates, or
fewer than two items with ready outcomes, as applicable.

Do not read the Historical Signal Lab as a trading backtest. It has no
historical seller asking prices, does not use the asking-price verdict, and
does not represent completed trades, realized returns, or profit. Repeated
daily observations of the same item are item-date observations, not independent
trades.

The value regression model predicts `log(value)`. The dashboard converts the
final model prediction back to normal value units for readability, but SHAP
feature contributions stay in log-space and are presented as relative drivers,
not exact per-feature money amounts.

## Current status

The ingestion pipeline, feature builder, CLI, dashboard, trade simulator,
snapshot trend views, Market Change Alerts, Historical Signal Lab, value
regression, and SHAP explainability are working. The main deferred modeling
work is richer trend forecasting once enough long-term snapshot history exists
and refinement of structural features such as prestige/item-family signals.
