# configs (all)

One YAML file per experiment or ablation. A result should be repeatable from its config alone.
VLM prompts go in `prompts/`.

| Key | Meaning |
|-----|---------|
| `name` | folder under `results/` and `traces/` |
| `system` | `b0` (no edit), `b1` (histogram match), `b1_low` (the same at alpha 0.25), `b2` (one VLM call), `grid` (best of fixed edits by the critic, no VLM), `agent` (the loop), `fixed` (the one call in `start`, no VLM) |
| `split` | `dev` (default) or `test`; the test split also needs `--allow-test` |
| `k` | reference photos per image, 1 to 10 (default 5) |
| `start` | a tool call such as `{tool: moment_match, alpha: 0.25}`: where `agent` begins, or what `fixed` does |
| `steer` | `agent` only: take each slider's direction from the measured numbers (default false) |
| `critic` | `agent` ablations: `both` (default), `numeric` (no VLM judge), `vlm` (the judge's marks rank, no hard limit), `none` (one round, unchecked) |
| `words` | `agent` ablation: the planner reads a VLM description of the references where it would read their numbers (not with `steer`) |
| `first` | only the first N ids of the split; the folder keeps its name |

`run_experiment.py` can override `k`, `split` and `first` (`--k`, `--split`, `--first`); another `k`
or split gets its own folder (`b1-k3`, `b1-test`). `ablation_*.yaml` are the week 5 ablations, each
`agent_start_steer` with one thing changed (`ablation_region_start_only` is its start without a
loop, and `ablation_text_refs` also drops `steer`, which needs the numbers).

`agent_start_steer` is the system in use. `agent_start` is the same without `steer`, `agent_hist` is
`agent_start` from `hist_match`, `start_only` the start without a loop, `exp1_agent` week 3's loop.
