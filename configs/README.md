# configs (all)

One YAML file per experiment or ablation. A result should be repeatable from its config alone.
VLM prompts go in `prompts/`.

| Key | Meaning |
|-----|---------|
| `name` | folder under `results/` and `traces/` |
| `system` | `b0` (no edit), `b1` (histogram match), `b1_low` (the same at alpha 0.25), `b2` (one VLM call), `grid` (best of fixed edits by the critic, no VLM), `agent` (the loop) |
| `split` | `dev` (default) or `test`; the test split also needs `--allow-test` |
| `k` | reference photos per image, 1 to 10 (default 5) |
