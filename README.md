# biopsy

![License](https://img.shields.io/github/license/adamthuvesen/biopsy) ![Python](https://img.shields.io/badge/python-3.11%2B-blue)

`biopsy` is a Python library and CLI that ranks modeling risks before you train.
Give it a file, dataframe, or warehouse table and it tells you which features
to investigate, how the data changes over time, and where to start with
preprocessing and validation.

A strong predictor can be a warning sign. If a team backfills a feature after
customers churn, a random split can make that feature look useful. `biopsy`
checks whether the signal holds up when you train on earlier rows and predict
later ones.

## Quickstart

Install from source with Python 3.11+ and `uv`. The demo generates a temporary
CSV of synthetic customer records and prints a ranked report. It needs no
credentials or external dataset.

```bash
git clone https://github.com/adamthuvesen/biopsy.git
cd biopsy
uv venv && source .venv/bin/activate
uv pip install -e .
biopsy demo --rows 1000 --no-html
```

Look for two critical findings near the top of the report. Both features
use the outcome, but only one loses its signal under a time split.

- **Direct leakage.** The demo derives `days_since_last_login` from `churned`
  for every customer. The feature separates the two classes perfectly.
- **Temporal leakage.** `cohort_engagement_v2` contains noise for older
  signups. Only the most recent 30% or so have values backfilled from churn.

## How the time check works

With a target and a timestamp, `biopsy` scores each eligible feature on two
70/30 splits. One shuffles the rows. The other trains on the earliest 70%
and tests on the latest 30%. The predictive power score (PPS) measures how
much a shallow decision tree improves on a simple baseline.

In the demo, the shuffled split puts backfilled examples in both sets.
Sorting by `signup_date` leaves the tree with noise to learn from. Here are
the results for `cohort_engagement_v2` in two runs of the seeded demo.

| Demo rows | Shuffled PPS | Time-ordered PPS | Early vs. late drift (KS) |
| ---: | ---: | ---: | ---: |
| 1,000 | 0.34 | 0.00 | 0.50 |
| 5,000 | 0.39 | 0.00 | 0.53 |

A PPS of zero means the tree failed to beat the baseline. The Kolmogorov–Smirnov
(KS) statistic shows how much the feature distribution changed. A score drop
can also reflect a real change in customer behavior. Check when the feature
first became available and whether you could have computed it at prediction time.

## Profile your data

Start with `doctor` to inspect the schema and candidate columns. Choose the
timestamp that reflects when you would make the prediction, especially if
the table also includes update or ingestion dates.

```bash
biopsy doctor train.parquet
biopsy profile train.parquet --target label --time event_time \
  --html report.html --save train.json --pipeline preprocess.py
```

The same profile is available in Python. Use it to inspect findings in a
notebook or build checks into a training workflow.

```python
from biopsy import profile

prof = profile("train.parquet", target="label", time_col="event_time")
for finding in prof.top_findings(severity="critical"):
    print(finding.title)

features = prof.feature_shortlist(limit=20)
plan = prof.action_plan()
```

## What to review before training

The report ranks findings by severity and pairs them with a modeling plan.
DuckDB computes column statistics and Pearson correlations. The Python
analysis adds predictive scores, temporal checks, and feature grouping.

- **Data quality.** Inspect missing values, outliers, identifiers, dates
  stored as strings, and constant or nearly constant columns.
- **Signal and redundancy.** Compare PPS, mutual information, Spearman
  correlation, and AUC. The shortlist picks representatives from correlated
  groups. Use `--deep` for pairwise mutual information and permutation importance.
- **Preprocessing and validation.** Review suggested drops, imputations,
  encodings, transforms, split strategy, cross-validation, and class imbalance
  handling. The generated `preprocess.py` builds an unfitted scikit-learn
  `ColumnTransformer`. Resolve flagged features before fitting it on training rows.
- **Drift between datasets.** Run `biopsy compare train.parquet eval.parquet --target label`
  to check schema, target, and distribution changes. Use `biopsy diff train.json eval.json`
  to see which findings appeared, cleared, or changed severity across saved profiles.

## Limitations

`biopsy` is early software. Treat its recommendations as starting points and
validate the model on a holdout that matches how you will use it.

- **Time coverage.** The leakage check needs at least 1,000 timestamped rows,
  10 distinct time values, and enough usable examples per feature. A missing
  score leaves the question open.
- **Feature availability.** A leak present throughout history can survive both
  splits, as `days_since_last_login` does in the demo. Check the source of
  unusually strong signals even when the scores agree.
- **Remote reads.** Warehouse access is read-only. You still need credentials
  and network access, and queries can incur costs.

## Documentation

- [Temporal leakage](docs/temporal.md) explains the scoring rules, thresholds, and demo output.
- [CLI and configuration](docs/usage.md#cli) covers commands, filters, saved reports, and TOML profiles.
- [Python API](docs/usage.md#python-api) shows dataframe inputs, modeling helpers, and profile comparisons.
- [Warehouse sources](docs/warehouses.md) lists drivers, credentials, and sampling behavior by backend.
- [Architecture](docs/architecture.md) maps the analysis, reporting, and test modules.
