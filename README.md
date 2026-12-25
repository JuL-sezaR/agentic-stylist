# agentic-stylist

An agent that gives a photo the look of reference images: a vision-language model plans an edit,
tools apply it, a critic scores it, and the loop repeats until the result is good enough.

**Status:** week 2 (baselines B0 to B2 and the experiment runner). Plan and task owners: [Todo.md](Todo.md).

## Setup

Needs [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com/download) and an NVIDIA GPU
(PyTorch is the CUDA 13.0 build; uv downloads Python 3.14 itself).

```powershell
git clone https://github.com/JuL-sezaR/agentic-stylist.git
```
```powershell
cd agentic-stylist
```
```powershell
uv sync
```
```powershell
ollama pull qwen3.5:9b
```

Check that it works:

```powershell
uv run python -c "import agent, tools, eval"
```
```powershell
uv run python scripts/check_gpu.py
```
```powershell
uv run pytest
```

One LPIPS test is skipped until the AlexNet weights (233 MiB) are cached; this downloads them:

```powershell
uv run python -c "from eval import metrics; from skimage.data import astronaut; metrics.lpips(astronaut(), astronaut())"
```

## Data

Read the licences in [docs/data.md](docs/data.md) first. Downloads resume per file: a re-run skips
complete files, and an interrupted file starts again from the beginning.

```powershell
uv run python scripts/download_data.py fivek
```
```powershell
uv run python scripts/download_data.py magicbrush
```
```powershell
uv run python scripts/download_data.py unsplash --zip unsplash-research-dataset-lite-latest.zip
```
```powershell
uv run python scripts/prepare_fivek.py
```

The last one renders FiveK to the aligned sRGB pairs that every experiment uses. The Unsplash zip
comes from <https://unsplash.com/data/lite/latest>. The committed splits are in `splits/`; the test
ids are frozen.

## Experiments

```powershell
uv run python scripts/run_experiment.py --config configs/b1.yaml
```
```powershell
uv run python scripts/run_diagnostics.py
```

One config per run (`configs/README.md`); results go to `results/<name>/`. B2 needs Ollama running.
`run_diagnostics.py` needs B1's images, so run `configs/b1.yaml` first. The test split is frozen:
running it needs `--allow-test`.

## Asking the VLM

```python
from pydantic import BaseModel
from agent.vlm import ask

class Answer(BaseModel):
    warm: bool

ask(["photo.jpg"], "Is this photo warm-toned?", Answer)  # {'warm': ...}
```

Ollama must be running. Answers are cached in `.cache/vlm/`; delete that folder to ask again
(for example after re-pulling a model).

## Layout

Each folder has a README saying what goes in it.

| Path | Contents | Owner |
|------|----------|-------|
| `src/agent` | VLM access, planner, loop | A |
| `src/tools` | colour and edit tools | B |
| `src/eval` | metrics, critic numbers, traces | C |
| `app` | demo and trace viewer | C |
| `configs` | experiment configs and prompts | all |
| `scripts` | one-off commands (download, benchmark, experiments) | all |
| `splits` | dev, test and reference image IDs | C |
| `notebooks` | exploration and plots | all |
| `results` | metric tables and plots for the report | C |
| `traces` | per-run agent traces | all |
| `tests` | pytest tests | all |
| `docs` | proposal, decisions, data licences, figures | all |
| `data` | datasets, **never committed** (licences) | - |

Dependencies are pinned in `uv.lock`. Add one with `uv add <name>` and commit both
`pyproject.toml` and `uv.lock`.

## Results

None yet. The baseline table arrives in week 2.
