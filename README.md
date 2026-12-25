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
GPU, which other jobs shared during the agent run; model calls are the VLM answers a system needs.

| System | PSNR (dB) ↑ | SSIM ↑ | ΔE00 ↓ | LPIPS ↓ | s/image | Model calls/image |
|---|---:|---:|---:|---:|---:|---:|
| B0, no edit | 19.53 (18.45 to 20.63) | 0.831 (0.800 to 0.860) | 10.62 (9.28 to 12.00) | 0.132 (0.116 to 0.147) | 0.00 | 0 |
| B1, histogram match | 15.96 (14.98 to 16.94) | 0.675 (0.638 to 0.711) | 16.16 (14.69 to 17.70) | 0.295 (0.263 to 0.326) | 0.09 | 0 |
| B2, one VLM call | 16.88 (15.94 to 17.85) | 0.746 (0.711 to 0.780) | 14.59 (13.20 to 16.03) | 0.232 (0.206 to 0.258) | 4.62 | 1 |
| **Agent** | 20.29 (19.19 to 21.41) | 0.845 (0.814 to 0.872) | 10.10 (8.89 to 11.37) | 0.125 (0.109 to 0.141) | 15.6 | 3.9 |

The two fixed edits to hold the agent against. The second is the agent's own first step, so only what
is left above it is the loop's work.

| Fixed edit | PSNR (dB) ↑ | SSIM ↑ | ΔE00 ↓ | LPIPS ↓ | s/image | Model calls/image |
|---|---:|---:|---:|---:|---:|---:|
| B1 at alpha 0.25 | 20.26 (19.18 to 21.36) | 0.838 (0.808 to 0.864) | 10.04 (8.88 to 11.22) | 0.136 (0.120 to 0.151) | 0.09 | 0 |
| `moment_match` at 0.25, the agent's start | 20.30 (19.23 to 21.38) | 0.843 (0.812 to 0.870) | 10.04 (8.88 to 11.26) | 0.124 (0.110 to 0.140) | 0.09 | 0 |

Kept from week 3, with the old score: its agent (ΔE00 10.42) and a control with no VLM, the best of
24 fixed edits by the critic (10.55).

| ΔE00 by images | B0 | B1 at 0.25 | Start alone | Agent | Week 3 agent |
|---|---:|---:|---:|---:|---:|
| tuning, 1 to 25 | 10.64 | 10.27 | 10.28 | 10.39 | 10.35 |
| held out, 26 to 50 | 10.61 | 9.80 | 9.81 | 9.82 | 10.49 |

**What this says.**

- **The loop adds nothing on these numbers.** Against its own start the agent is 0.06 ΔE00 worse
  (paired 95% interval -0.16 to +0.34). It changed the start on 10 of 50 images: 5 better, 5 worse.
- The agent is ahead of no edit by 0.52 ΔE00 (-0.18 to 1.20, not conclusive), and all of that comes
  from the fixed low-strength match. B1 at 0.25 is level with it (0.07 lower).
- It beats B2 by 4.49 ΔE00 (3.18 to 5.86), mainly because it edits far less.
- Held out is not a clean confirmation: the start and its strength were chosen on ids 1 to 25, but
  their numbers on ids 26 to 50 were already known.
- The reference statistics barely say which way to edit (week 3: the style term does not correlate
  with closeness to the expert). Picking the best of 24 edits *with the expert's image*, an oracle no
  system may use, would score 7.05, so the tools are not the limit.
- **For the team:** learning the expert's change from the references' before and after pairs may be
  what it takes. Today's setting rule forbids that, and we have not tested it.

**Instruction edits** work only sometimes: of four MagicBrush dev examples one was right, one partial,
one weak and one wrong, and the judge accepted all four. Pixels outside the mask are byte-identical.
**Full resolution:** on 12 photos of about 10 megapixels the result keeps the original's fine detail
(correlation 0.98, against 0.27 for enlarging the small result).

Details are in [docs/decisions.md](docs/decisions.md); per-image numbers in `results/`
(`dev_table.csv`, `dev_paired.csv`); week 3's failures in
[docs/failures-week3.md](docs/failures-week3.md), the thresholds in
[docs/thresholds.md](docs/thresholds.md).
