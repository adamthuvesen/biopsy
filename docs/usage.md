# Using biopsy

Follow the [quickstart](../README.md#quickstart) to install the base package.
Use the CLI to explore a dataset and save a report, or work with the same
profile objects directly in Python.

## Optional extras

```bash
uv pip install -e ".[dataframe]"   # pandas, polars, pyarrow
uv pip install -e ".[warehouse]"   # BigQuery, Snowflake, Postgres, object stores
uv pip install -e ".[dev]"         # tests and linting
```

## CLI

Run `biopsy profile --help` for the full option list. Use `compare` to
measure drift between datasets and `diff` to compare saved findings from
an earlier run (A) with a later run (B). Use `render` to rebuild a report
without rereading the data.

```bash
biopsy profile <file-or-uri> [options]
biopsy compare <A> <B> [options]
biopsy diff <a.json> <b.json>
biopsy doctor <file-or-uri>
biopsy init <file>
biopsy notebook <out.ipynb> --file <data> --target <col>
biopsy render <profile.json> --html <out.html>
biopsy demo --rows 5000
```

### Profile options

| Flag | Meaning |
|---|---|
| `--target, -t COL` | Target column for predictive metrics |
| `--time COL` | Time column for temporal checks; auto-detected when possible |
| `--exclude, -x COL` | Omit a column from analysis; repeatable |
| `--exclude-file PATH` | Omit columns listed one per line |
| `--filter, -w EXPR` | Filter rows before profiling; repeatable |
| `--sample N` | Sample N rows before profiling |
| `--target-sample N` | Sample size for target metrics; default `30000` |
| `--fast / --deep` | `--deep` adds pairwise MI and permutation importance |
| `--max-cols N` | Cap columns in the pairwise MI pass |
| `--shortlist N` | Limit the feature shortlist |
| `--html PATH` | Write an HTML report |
| `--save PATH` | Save profile JSON |
| `--pipeline PATH` | Write sklearn preprocessor code |
| `--config PATH` | Load defaults from TOML |
| `--open` | Open the HTML report |

### Filters

Append one or more of these options to `biopsy profile data.parquet`.

```bash
--filter 'segment in train,test'
--filter 'value > 0'
--filter 'event_time is not null'
--filter 'label == positive'
```

### Configuration

Save shared defaults in `biopsy.toml`. A named profile can override them for
a particular run. Here the deep profile loads Plotly from a CDN, so viewing
its charts requires a connection.

```toml
target = "target"
time = "snapshot_date"
filter = ["segment in A,B,C"]
exclude = ["account_key", "segment"]
fast = true

[profiles.deep]
fast = false
plotly_cdn = true
```

```bash
biopsy profile data.parquet --config biopsy.toml
biopsy profile data.parquet --config biopsy.toml --profile-name deep --html report.html
```

Generate a starter config:

```bash
biopsy init data.parquet
```

## Python API

The Python defaults include pairwise mutual information and permutation
importance. To match the faster CLI defaults, pass `deep_correlations=False`
and `target_permutation=False`. The examples below use your own files and
column names.

### Files and dataframes

For a local file, filters run before sampling. Here the sample comes from
training and validation rows only.

```python
from biopsy import profile

prof = profile(
    "training.parquet",
    target="label",
    time_col="event_time",
    exclude=["row_id"],
    where=["split in train,validation"],
    sample=50_000,
)
```

Profile a dataframe:

```python
import pandas as pd
from biopsy import profile

df = pd.read_parquet("training.parquet")
prof = profile(df, target="label", source_name="training")
```

### Inspect and save a profile

```python
prof.findings_records()
prof.target_signal_records()
prof.shortlist_records()
prof.action_plan().records()
prof.save("profile.json")

prof.findings_frame()       # when pandas is installed
prof.columns_frame()
prof.target_signal_frame()
prof.shortlist_frame()

profile(df, target="label").show()  # notebook HTML
```

### Modeling helpers

```python
plan = prof.action_plan()
plan.review
plan.drop
plan.impute
plan.encode
plan.transform
plan.split
plan.cv
plan.class_strategy

code = prof.to_sklearn_pipeline_code()
```

### Compare distributions

```python
from biopsy import compare_profiles

prof_train = profile("train.parquet", target="label")
prof_eval = profile("eval.parquet", target="label")
report = compare_profiles(prof_train, prof_eval)
report.schema.added
report.schema.removed
report.target
report.top(10)
```

### Track changes in findings

Call `diff` on the older profile so that `appeared` refers to new findings.

```python
old = profile("old.parquet", target="label")
new = profile("new.parquet", target="label")

diff = old.diff(new)
diff.appeared
diff.resolved
diff.severity_changed
diff.rank_changed
```

### Supported inputs

- CSV, TSV, Parquet, and JSON paths
- pandas, Polars, Arrow, and DuckDB relation objects
- `s3://`, `gs://`, `https://`, `postgres://`, `bigquery://`, and `snowflake://`
  URIs

Pandas, Polars, Arrow, and warehouse drivers are optional dependencies.

For credentials and backend-specific behavior, see [warehouse sources](warehouses.md).

## Development

Install the dev extra first. From the repository root, run the checks below.

```bash
uv run pytest tests/ -q
uv run ruff check src tests
uv run mypy
uv run biopsy demo --rows 1000
```
