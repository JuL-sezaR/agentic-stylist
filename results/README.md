# results (owner: C)

Metric CSVs, tables and plots that the report quotes, one subfolder per experiment.
Small files only. Each result names the config that made it.

`results/<name>/` comes from `configs/<name>.yaml`: `metrics.csv` (one row per image) and
`summary.csv` (means with 95% bootstrap intervals). `seconds` is the wall time of that run, so a
re-run that reads VLM answers from the cache is faster; `model_calls` counts the answers a system
needs, `new_calls` the requests really made. `diagnostics/` holds the critic numbers.
