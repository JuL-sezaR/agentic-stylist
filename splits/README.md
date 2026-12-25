# splits (owner: C)

Which images are dev, test and reference, plus the random seed. **Committed**, unlike `data/`.
IDs only, never images. `tests/test_splits.py` proves that dev, test and references do not overlap.

| File | Contents |
|------|----------|
| `fivek_ids.txt` | 400 of the 5000 FiveK ids (`Get-Random -Count 400 -SetSeed 42`) |
| `fivek.json` | expert C; 50 dev, 200 test, 150 reference-pool ids; 10 ordered references per dev and test id (K references = the first K) |
| `magicbrush.json` | 50 dev and 150 test first turns, as `(img_id, turn_index)` |
| `unsplash.json` | 30 photos with an instruction each, 10 reference photos that share the `sunset` keyword |

Rebuild with `uv run python scripts/make_splits.py` (seed in each file). **Do not run, tune on or
look at the test ids before the freeze.**
