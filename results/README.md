# results (owner: C)

Metric CSVs, tables and plots that the report quotes, one subfolder per experiment.
Small files only. Each result names the config that made it.

`results/<name>/` comes from `configs/<name>.yaml`: `metrics.csv` (one row per image) and
`summary.csv` (means with 95% bootstrap intervals). `seconds` is the wall time of that run, so a
re-run that reads VLM answers from the cache is faster; `model_calls` counts the answers a system
needs, `new_calls` the requests really made. `diagnostics/` holds the critic numbers.

`dev_table.csv` and `dev_paired.csv` (`scripts/report_dev.py`) compare all systems per half of the
dev set. `critic/` holds the critic's numbers for every grid edit (`candidates.csv`) and what was
read from them; `critic_vs_truth.png` is its figure. `correlation.csv` is the week 3 score;
`correlation_current.csv` and `score_view.csv` are the current score (`scripts/check_score.py`).

`instruction/` comes from `scripts/check_instruction.py`, `fullres/` from
`scripts/check_fullres.py --run agent_start_steer --limit 12`. `agent/` and `grid/` were made with the week 3 score
(commit `c8410fd`); the code still computes it when a run has no `start`.

Week 5, dev only: `ablation_*/` and `ablation.csv` (one change each), `k_sweep/<name>-k<K>/`,
`exp1_k_sweep.csv` and `k_sweep.png` (K = 5 is read from `results/<name>/`), all three built by
`scripts/report_week5.py`; `exp2_magicbrush.csv` and `exp2_summary.csv`
(`scripts/run_magicbrush.py --limit 30`); `cost.csv` (`scripts/measure_cost.py`); `dev_stats.csv`
(every system against B2); `error_cases.csv` (`scripts/error_analysis.py`); `example_trace.json` is
one agent trace for the notebook.

Experiment 3: `exp3_<set>/` holds `metrics.csv` and `summary.csv` (`scripts/run_exp3.py`; `routed` is the mode the router chose, the agent always did both)
and `judge_pairs.csv`, `judge_marks.csv` and `judge_summary.csv` (`scripts/judge_exp3.py`; a tie counts
half in the win rate). `human_pairs.csv` has one row per answer without names or times,
`human_summary.csv` the win rate (`scripts/survey_exp3.py score`). `exp3_own/` is the photo set of the human
study, not judged by the VLM; its `sources.csv` lists the stock photos (no picture is in the repo).
