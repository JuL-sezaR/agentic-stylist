# agentic-stylist

An agent that gives a photo the look of reference images: a vision-language model plans an edit,
tools apply it, a critic scores it, and the loop repeats until the result is good enough.

**Status:** week 4, first complete version (style, instruction edits, full resolution, trace viewer). Plan and task owners: [Todo.md](Todo.md).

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

## Use it

With Ollama running:

```powershell
uv run python scripts/stylist.py --photo photo.jpg --ref ref1.jpg ref2.jpg
```
```powershell
uv run python scripts/stylist.py --photo photo.jpg --instruction "make the plate blue"
```

Give both for "the reference look, then the edit". The result keeps the photo's full resolution and
is saved under `traces/runs/`. The first instruction edit loads the editor (about 5 GB on disk).
Look at saved runs, without Ollama:

```powershell
uv run python app/viewer.py
```

## Experiments

```powershell
uv run python scripts/run_experiment.py --config configs/b1.yaml
```
```powershell
uv run python scripts/run_experiment.py --config configs/agent_start.yaml
```
```powershell
uv run python scripts/run_diagnostics.py
```
```powershell
uv run python scripts/report_dev.py
```
```powershell
uv run python scripts/show_trace.py traces/agent_start/a0222-NKIM_MG_2635.json
```

`report_dev.py` needs these configs to have run: `b0`, `b1`, `b1_low`, `b2`, `grid`, `exp1_agent`,
`start_only`, `agent_hist`, `agent_start`, `agent_start_steer`. One config per run (`configs/README.md`); results go to `results/<name>/` (`<name>-limit<N>` with `--limit`). B2 and the agent need Ollama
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
GPU with the models already loaded; model calls are the VLM answers a system needs (of the agent's
187, 8 came from the cache).

| System | PSNR (dB) ↑ | SSIM ↑ | ΔE00 ↓ | LPIPS ↓ | s/image | Model calls/image |
|---|---:|---:|---:|---:|---:|---:|
| B0, no edit | 19.53 (18.45 to 20.63) | 0.831 (0.800 to 0.860) | 10.62 (9.28 to 12.00) | 0.132 (0.116 to 0.147) | 0.00 | 0 |
| B1, histogram match | 15.96 (14.98 to 16.94) | 0.675 (0.638 to 0.711) | 16.16 (14.69 to 17.70) | 0.295 (0.263 to 0.326) | 0.09 | 0 |
| B1 at alpha 0.25 | 20.26 (19.18 to 21.36) | 0.838 (0.808 to 0.864) | 10.04 (8.88 to 11.22) | 0.136 (0.120 to 0.152) | 0.09 | 0 |
| B2, one VLM call | 16.88 (15.94 to 17.85) | 0.746 (0.711 to 0.780) | 14.59 (13.20 to 16.03) | 0.232 (0.206 to 0.258) | 4.62 | 1 |
| Agent (week 3 loop) | 19.82 (18.69 to 20.98) | 0.834 (0.802 to 0.863) | 10.42 (9.05 to 11.83) | 0.130 (0.113 to 0.146) | 13.9 | 3.7 |

Control without a VLM, not a system we propose: the best of 24 fixed edits and no edit, picked by the
agent's numeric critic.

| Control | PSNR (dB) ↑ | SSIM ↑ | ΔE00 ↓ | LPIPS ↓ | s/image | Model calls/image |
|---|---:|---:|---:|---:|---:|---:|
| Grid + numeric critic | 19.74 (18.63 to 20.88) | 0.834 (0.802 to 0.863) | 10.55 (9.18 to 11.93) | 0.131 (0.115 to 0.147) | 3.0 | 0 |

The critic's two score settings were tuned on dev ids 1 to 25 and ids 26 to 50 are held out from
them (ΔE00). The held-out half is not untouched: the week 2 content and clipping limits were read off
all 50, though none of the agent's 92 edits hit one.

| Images | B0 | B1 | B1 at 0.25 | B2 | Agent | Grid |
|---|---:|---:|---:|---:|---:|---:|
| tuning, 1 to 25 | 10.63 | 17.08 | 10.27 | 15.96 | 10.35 | 10.43 |
| held out, 26 to 50 | 10.61 | 15.25 | 9.80 | 13.23 | 10.49 | 10.67 |

**What this says.**

- The agent beats B2 by 4.18 ΔE00 (paired 95% interval 2.48 to 5.92, better on 37 of 50 images),
  **mainly because it hardly edits: 47 of its 50 results are the input unchanged.** Against no edit
  it gains 0.20 (0.00 to 0.45), from three images. It has not learned the look.
- `hist_match` at alpha 0.25 has a lower mean ΔE00 than the agent (0.38 lower; the interval, -0.20 to
  0.97, includes zero). Alpha 0.25 was the best alpha on ids 1 to 25.
- The grid control is level with the agent (agent 0.13 lower, -0.36 to 0.67), with no VLM and a fifth
  of the time.
- Matching fails badly at full strength; at low strength it is slightly ahead of no edit, not
  conclusively. The references are five other scenes, and their statistics barely say which way to
  edit: the critic's style term does not correlate with closeness to the expert (-0.08); only its
  penalty on edit size does.
- The tools are not the limit. Picking the best of the same 24 edits *with the expert's image* (an
  oracle, never available to a system) would score ΔE00 7.05.
- **For the team:** with reference photos alone we did not clearly beat no edit. Learning the expert's
  change from the references' before and after pairs may be what it takes. Today's setting rule
  forbids that, and we have not tested it.

Per-image numbers are in `results/` (`dev_table.csv`, `dev_paired.csv`, `critic/`), the failures in
[docs/failures-week3.md](docs/failures-week3.md), the thresholds in
[docs/thresholds.md](docs/thresholds.md).
