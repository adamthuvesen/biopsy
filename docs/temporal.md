# Investigating temporal leakage

A feature can predict an outcome because somebody updated it *after* the
outcome was known. The [synthetic generator](../src/biopsy/demo.py) plants
two versions of this mistake. Run the smaller demo for the report below or
the larger one to see how the warning changes with sample size.

```bash
biopsy demo --rows 1000 --no-html
biopsy demo --rows 5000 --no-html
```

## Read the report

These excerpts from the 1,000-row run show the difference between a feature
to investigate and a column the plan recommends dropping.

```text
demo.csv  1,000 rows
biopsy  demo.csv   1,000 rows × 15 cols   target churned

─────────────────────────────────── Findings ───────────────────────────────────
 ■  `days_since_last_login` may leak the target (score=1.00)
    Predictive score against `churned` is suspiciously high. Check whether this
column was computed from the target.
 ■  `cohort_engagement_v2` may leak future information
    Random-CV predictive signal (0.34) but time-ordered split scores near zero
(0.00) with strong drift (KS=0.50).
 ▲  `status` is constant
 ▲  `constant_col` is constant
 ▲  `user_id` looks like an identifier

──────────────────────────── Action plan → churned ─────────────────────────────
  type         column                  action
  drop         status                  drop
  drop         constant_col            drop
  drop         user_id                 drop
  transform    revenue                 log1p
  impute       income                  median
  review       days_since_last_login   review
  review       cohort_engagement_v2    review
```

## Interpret the scores

The temporal section calls its shuffled score “random CV”. In this section,
[the implementation](../src/biopsy/temporal.py) uses one shuffled holdout
and one chronological holdout. The separate target-signal ranking can use
cross-validation and produce a different number for the same feature.

1. **Order the data.** Specify `--time` if several date columns exist.
   With one temporal column, biopsy selects it automatically. The split check
   samples up to 50,000 rows with non-null timestamps and sorts by time.
   It needs 1,000 such rows and at least 10 distinct time values. With fewer
   distinct values, the report can still summarize the target by period.
2. **Measure predictive power.** For each split, train on 70% of the rows
   and test on the remaining 30%. A depth-four decision tree uses one feature
   at a time. Classification compares weighted F1 against the majority class.
   Regression compares mean absolute error against the training median.
   [PPS](../src/biopsy/correlations.py) measures the fraction of possible
   improvement over that baseline, floored at zero. Missing pairs or sparse
   classes can leave a feature without a reliable score.
3. **Measure drift.** Compare the early and late feature distributions.
   Numeric features use the two-sample KS statistic. Categorical and boolean
   features use total variation over common values.

The detector tests these rules in order. The gap is shuffled PPS minus
chronological PPS. Thresholds apply before rounding.

| Leakage rule | Shuffled PPS | Chronological PPS | Minimum gap | Minimum drift |
| --- | ---: | ---: | ---: | ---: |
| Score collapse | ≥ 0.35 | Any | 0.25 | None |
| Possible post-event values | ≥ 0.30 | < 0.05 | 0.25 | 0.15 |

In the 1,000-row run, the shuffled score of 0.34 falls below the first
threshold. A chronological score of 0.00 and drift of 0.50 trigger the
second rule. At 5,000 rows, 0.39 versus 0.00 already meets the first rule.
Drift alone can also prompt a warning about distribution changes.

## Check feature history

Trace the feature back to the source records available at prediction time.
Check join cutoffs, delayed labels, and backfills. If the feature was always
derived from the outcome, as with `days_since_last_login`, even the earlier
training rows contain the leak.

A review item can still appear in the generated preprocessor. To reproduce
the demo with both known leaks excluded, write a persistent CSV in a fresh
working directory and rerun the profile.

```bash
python -c "from biopsy.demo import write_demo_csv; write_demo_csv('demo.csv', n=5000)"
biopsy profile demo.csv --target churned --time signup_date \
  --exclude days_since_last_login --exclude cohort_engagement_v2 \
  --pipeline preprocess.py
```

For real data, rebuild suspect features from historical snapshots where
possible. Fit the preprocessor on the training partition only and evaluate
the full model on later, untouched observations.
