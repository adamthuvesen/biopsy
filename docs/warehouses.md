# Warehouse sources

Pass a URI to `profile`, `compare`, or `doctor`. Substitute your own host,
table, and target in these examples.

```bash
biopsy profile s3://my-bucket/events.parquet --target conversion
biopsy profile 'postgres://localhost/sales?table=public.orders' --target shipped
biopsy profile bigquery://my-project/analytics.events --target conversion --sample 50000
biopsy profile snowflake://my-acct/SALES.PUBLIC.ORDERS --target shipped --sample 50000
biopsy compare \
  'postgres://localhost/sales?table=public.train' \
  'postgres://localhost/sales?table=public.eval' \
  --target shipped
biopsy doctor snowflake://my-acct/SALES.PUBLIC.ORDERS
```

## Reads and sampling

Use read-only credentials. `doctor` requests schema information, which can
still involve network reads for remote files. A profile can trigger a paid
query or data transfer.

- **BigQuery and Snowflake** push filters and `--sample N` down to the
  remote query. The adapter uses `LIMIT N`, so rows may come from a narrow
  time range. Check coverage before interpreting temporal scores.
- **Object stores and Postgres** use DuckDB extensions. DuckDB applies
  reservoir sampling after filtering. The first run may download an extension.

## Credentials

Keep secrets out of URIs and configuration files. Set credentials in the
environment and review saved reports before sharing them.

| Scheme | Env vars |
|---|---|
| `s3://`, `s3a://` | Optional `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, `AWS_REGION`, `AWS_DEFAULT_REGION` |
| `gs://`, `gcs://` | Optional `GOOGLE_APPLICATION_CREDENTIALS` |
| `https://`, `http://` | Use public URLs. The adapter does not attach a bearer header. |
| `'postgres://`,' `postgresql://` | Optional libpq vars: `PGHOST`, `PGUSER`, `PGPASSWORD`, `PGDATABASE`, `PGPORT`, `PGSSLMODE` |
| `bigquery://` | Required `GOOGLE_APPLICATION_CREDENTIALS`; optional `BIGQUERY_PROJECT` |
| `snowflake://` | Required `SNOWFLAKE_ACCOUNT`, `SNOWFLAKE_USER`, and either `SNOWFLAKE_PRIVATE_KEY_PATH` or `SNOWFLAKE_PASSWORD`; optional `SNOWFLAKE_WAREHOUSE`, `SNOWFLAKE_ROLE`, `SNOWFLAKE_DATABASE`, `SNOWFLAKE_SCHEMA` |

Use a prefix for another credential set:

```bash
biopsy profile s3://staging-bucket/events.parquet --credentials-env STAGING
biopsy compare \
  'postgres://prod/sales?table=public.train' \
  'postgres://prod/sales?table=public.eval' \
  --credentials-env STAGING
# reads STAGING_AWS_ACCESS_KEY_ID, STAGING_AWS_SECRET_ACCESS_KEY, ...
```

## Installation

Install the extra for your backend or use `warehouse` for all drivers.
The object store and Postgres extras require no additional Python packages.

```bash
uv pip install -e ".[object-store]"
uv pip install -e ".[postgres]"
uv pip install -e ".[bigquery]"
uv pip install -e ".[snowflake]"
uv pip install -e ".[warehouse]"
```
