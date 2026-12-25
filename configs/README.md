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

`agent_start_steer` is the system in use. `agent_start` is the same without `steer`, `agent_hist` is
`agent_start` from `hist_match`, `start_only` the start without a loop, `exp1_agent` week 3's loop.
