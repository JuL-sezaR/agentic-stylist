# configs (all)

One YAML file per experiment or ablation. A result should be repeatable from its config alone.
VLM prompts go in `prompts/`.

| Key | Meaning |
|-----|---------|
| `name` | folder under `results/` and `traces/` |
| `system` | `b0` (no edit), `b1` (histogram match), `b2` (one VLM call) |
| `split` | `dev` (default) or `test`; the test split also needs `--allow-test` |
| `k` | reference photos per image, 1 to 10 (default 5) |
