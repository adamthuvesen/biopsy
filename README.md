# biopsy

![License](https://img.shields.io/github/license/adamthuvesen/biopsy) ![Python](https://img.shields.io/badge/python-3.11%2B-blue)

`biopsy` is a Python library and CLI that ranks modeling risks before you train.
Give it a file, dataframe, or warehouse table to find leakage, drift, and
redundant features. It also suggests a preprocessing plan.

A random split can make a feature backfilled after churn look predictive.
`biopsy` checks whether that signal survives when you train on earlier rows
and predict later ones.

## Quickstart

Install from source with Python 3.11+ and `uv`. The demo profiles a temporary
CSV of synthetic customer records without credentials.

```bash
git clone https://github.com/adamthuvesen/biopsy.git
cd biopsy
uv venv && source .venv/bin/activate
uv pip install -e .
biopsy demo --rows 1000 --no-html
```

Look for two critical findings in the churn report.

- **Direct leakage.** The demo derives `days_since_last_login` from `churned`
  for every customer, perfectly separating the two classes.
- **Temporal leakage.** Only the most recent signups (about 30%) have
  `cohort_engagement_v2` backfilled from churn. Older rows contain noise.

## How the time check works

Given a target and timestamp, `biopsy` scores each eligible feature twice.
Both splits train on 70% of rows and test on 30%. For `cohort_engagement_v2`,
the split determines whether training includes the leak.

- **Shuffled.** Both sets include backfilled values.
- **Time-ordered.** Sorting by `signup_date` leaves only noise in training.

The predictive power score (PPS) measures a shallow decision tree’s gain over
a simple baseline. In both runs, the time-ordered score falls to zero.

| Demo rows | Shuffled PPS | Time-ordered PPS | Early vs. late drift (KS) |
| ---: | ---: | ---: | ---: |
| 1,000 | 0.34 | 0.00 | 0.50 |
| 5,000 | 0.39 | 0.00 | 0.53 |

The Kolmogorov–Smirnov (KS) statistic measures the shift in feature values.
Behavior changes can also cause a score drop, so check whether the feature
was available at prediction time.

## Profile your data

Use `doctor` to inspect the schema. Set `--time` to the timestamp that
reflects when you would make the prediction.

```bash
biopsy doctor train.parquet
biopsy profile train.parquet --target label --time event_time \
  --html report.html --save train.json --pipeline preprocess.py
```

In Python, filter the findings and inspect the feature shortlist and plan.

```python
from biopsy import profile

prof = profile("train.parquet", target="label", time_col="event_time")
for finding in prof.top_findings(severity="critical"):
    print(finding.title)

features = prof.feature_shortlist(limit=20)
plan = prof.action_plan()
```

## What to review before training

DuckDB computes column statistics and Pearson correlations. The Python
analysis ranks risks by severity and suggests what to do next.

- **Data quality.** Check missing values, outliers, IDs, dates stored as
  strings, and nearly constant columns.
- **Feature selection.** Compare PPS, mutual information, Spearman correlation,
  and AUC. The shortlist picks one feature per correlated group. Add `--deep`
  for pairwise mutual information and permutation importance.
- **Preprocessing.** Review drops, imputations, encodings, and transforms.
  The generated scikit-learn `ColumnTransformer` can still include suspected
  leaks. Resolve them before fitting on training rows.
- **Validation.** Check the suggested split, cross-validation strategy,
  and handling of class imbalance.
- **Drift.** Use `biopsy compare` to check schema, target, and distribution
  changes across datasets. Use `biopsy diff` to track findings in saved profiles.

## Limitations

`biopsy` is early software. Validate its recommendations on a holdout that
matches how you'll use the model.

- **Time coverage.** The leakage check needs at least 1,000 timestamped rows, 10
  distinct time values, and enough usable examples per feature.
- **Persistent leaks.** A feature derived from the outcome throughout history
  can pass both splits. Check the source of unusually strong predictors.
- **Warehouse access.** Read-only queries require credentials and network
  access and may incur costs.

## Documentation

- [Temporal leakage](docs/temporal.md) explains the scoring rules, thresholds, and demo output.
- [CLI and configuration](docs/usage.md#cli) covers commands, filters, saved reports, and TOML profiles.
- [Python API](docs/usage.md#python-api) shows dataframe inputs, modeling helpers, and profile comparisons.
- [Warehouse sources](docs/warehouses.md) lists drivers, credentials, and sampling behavior by backend.
- [Architecture](docs/architecture.md) maps the analysis, reporting, and test modules.
