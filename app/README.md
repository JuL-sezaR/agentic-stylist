# app (owner: C)

The trace viewer: inputs, a before/after slider with histograms, and one card per round with the
tool, its settings, the scores and the critique. It reads saved runs only, so it needs no Ollama.

```
uv run python app/viewer.py
```

Then open http://127.0.0.1:7860 and pick a run. It lists:

- `runs/<name>`: made by `uv run python scripts/stylist.py --photo p.jpg --ref r.jpg --instruction "..."`
  (that command does need Ollama);
- `<experiment>/<id>`: made by `scripts/run_experiment.py`; the pictures come from `data/`.

Traces and outputs are git-ignored, so make at least one run on your laptop first.
