# agentic-stylist

An agent that gives a photo the look of reference images: a vision-language model plans an edit,
tools apply it, a critic scores it, and the loop repeats until the result is good enough.

**Status:** week 3 (the agent loop on the global colour path). Plan and task owners: [Todo.md](Todo.md).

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
uv run python scripts/run_experiment.py --config configs/exp1_agent.yaml
```
```powershell
uv run python scripts/run_diagnostics.py
```
```powershell
uv run python scripts/report_dev.py
```
```powershell
uv run python scripts/show_trace.py traces/agent/a0222-NKIM_MG_2635.json
```

`report_dev.py` needs all six configs to have run. One config per run (`configs/README.md`); results go to `results/<name>/` (`<name>-limit<N>` with `--limit`). B2 and the agent need Ollama
running.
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

**Dev set** (50 FiveK images, not the frozen test set), K = 5 references, scored against expert C at
512 px long edge. Means, with 95% bootstrap intervals. s/image is measured on an RTX 5080 Laptop
GPU with the models already loaded and no cached VLM answers.

| System | PSNR (dB) ↑ | SSIM ↑ | ΔE00 ↓ | LPIPS ↓ | s/image | Model calls/image |
|---|---:|---:|---:|---:|---:|---:|
| B0, no edit | 19.53 (18.45 to 20.63) | 0.831 (0.800 to 0.860) | 10.62 (9.28 to 12.00) | 0.132 (0.116 to 0.147) | 0.00 | 0 |
| B1, histogram match | 15.96 (14.98 to 16.94) | 0.675 (0.638 to 0.711) | 16.16 (14.69 to 17.70) | 0.295 (0.263 to 0.326) | 0.09 | 0 |
| B2, one VLM call | 16.88 (15.94 to 17.85) | 0.746 (0.711 to 0.780) | 14.59 (13.20 to 16.03) | 0.232 (0.206 to 0.258) | 4.62 | 1 |

**Both baselines are worse than no edit.** The references are five other photos of other scenes, so
matching their colours also moves colours that belong to the content. B2 has a lower ΔE00 than B1 on
33 of 50 images, and lower than B0 on only 13. B2 gave valid tool calls on 50 of 50 images (49
different plans). Per image numbers are in `results/`; diagnostics in `notebooks/diagnostics.ipynb`
and `docs/thresholds.md`.
