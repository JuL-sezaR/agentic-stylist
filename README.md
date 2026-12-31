# agentic-stylist

An agent that gives a photo the look of reference images: a vision-language model plans an edit,
tools apply it, a critic scores it, and the loop repeats until the result is good enough.

**Status:** week 6, experiments complete on dev and frozen test splits; ready for report and demo. Plan and task owners: [Todo.md](Todo.md).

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

On Windows the models are loaded one tensor at a time (`HF_DEACTIVATE_ASYNC_LOAD=1`, set in
`src/tools/__init__.py`): with Python 3.15 the threaded loading crashed the process without an error
message. Set the variable to `0` yourself to turn threaded loading back on.

Two LPIPS tests are skipped until the AlexNet weights (233 MiB) are cached; this downloads them:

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

An instruction edit is a best attempt that nothing has verified: check it by eye. Give both for "the
reference look, then the edit". The result keeps the photo's full resolution and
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
uv run python scripts/run_experiment.py --config configs/agent_start_steer.yaml
```
```powershell
uv run python scripts/run_diagnostics.py
```
```powershell
uv run python scripts/report_dev.py
```
```powershell
uv run python scripts/show_trace.py traces/agent_start_steer/a0222-NKIM_MG_2635.json
```

`report_dev.py` needs these configs to have run: `b0`, `b1`, `b1_low`, `b2`, `grid`, `exp1_agent`,
`start_only`, `agent_hist`, `agent_start`, `agent_start_steer`. One config per run (`configs/README.md`); results go to `results/<name>/` (`<name>-limit<N>` with `--limit`). B2 and the agent need Ollama
running.
`run_diagnostics.py` needs B1's images, so run `configs/b1.yaml` first. The test split is frozen:
running it needs `--allow-test`.

## Week 5 runs

Dev set. Ollama must be running, except for B1 and the start alone.

```powershell
foreach ($c in "no_critic","numeric_critic","vlm_critic","region_start","region_start_only","text_refs") { uv run python scripts/run_experiment.py --config configs/ablation_$c.yaml }
```
```powershell
foreach ($k in 1,3,10) { foreach ($c in "b1","start_only") { uv run python scripts/run_experiment.py --config configs/$c.yaml --k $k --out results/k_sweep } }
```
```powershell
foreach ($k in 1,3,10) { foreach ($c in "b2","agent_start_steer") { uv run python scripts/run_experiment.py --config configs/$c.yaml --k $k --first 20 --out results/k_sweep } }
```
```powershell
uv run python scripts/report_week5.py
```
```powershell
uv run python scripts/measure_cost.py
```
```powershell
uv run python scripts/error_analysis.py
```
```powershell
uv run python scripts/run_magicbrush.py --limit 30
```
```powershell
uv run python -m nbconvert --to notebook --execute --inplace notebooks/final.ipynb
```

### Test runs (frozen test splits — completed)

The frozen test-split runs have been executed and committed under `results/` (PR #21). On Linux/bash,
replace the PowerShell `foreach ($c in ...)` loops below with `for c in ...; do ...; done`.
Experiment 1 on the first 100 test ids (raise `--first` up to 200), K = 5 then the sweep:

```powershell
foreach ($c in "b0","b1","start_only","b2","agent_start_steer") { uv run python scripts/run_experiment.py --config configs/$c.yaml --split test --first 100 --allow-test }
```
```powershell
foreach ($k in 1,3,10) { foreach ($c in "b1","start_only","b2","agent_start_steer") { uv run python scripts/run_experiment.py --config configs/$c.yaml --k $k --split test --first 100 --allow-test --out results/k_sweep } }
```
```powershell
uv run python scripts/report_week5.py --split test --first 100
```

Experiment 2 on the 150 MagicBrush test turns:

```powershell
uv run python scripts/run_magicbrush.py --split test --allow-test
```

### Experiment 3 (reference look plus an instruction)

The agent against a single pass (B2's one VLM call, then one pass of the instruction editor, nothing
checked). There is no ground truth: the results are compared by style distance, by a local judge that
is not a Qwen model, and by people. Try two photos first; an interrupted run continues where it stopped.

```powershell
uv run python scripts/run_exp3.py --set unsplash --limit 2
```
```powershell
uv run python scripts/run_exp3.py --set unsplash
```
```powershell
ollama pull ministral-3:8b
```
```powershell
uv run python scripts/judge_exp3.py --set unsplash
```

The human study uses photos we picked ourselves, in `data/own/` (stock photos, listed in
`results/exp3_own/sources.csv`; layout in [docs/data.md](docs/data.md)), because photos of the Unsplash
Lite dataset must not be published:

```powershell
uv run python scripts/run_exp3.py --set own
```
```powershell
uv run python scripts/survey_exp3.py make
```
```powershell
uv run python scripts/survey_exp3.py score data/own/survey/answers.csv
```

`make` writes the question sheets, the texts for a Google Form and the secret key to
`data/own/survey/`; `score` reads the form's CSV export and writes `results/human_pairs.csv` and
`results/human_summary.csv`.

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
| **Agent** | 20.41 (19.32 to 21.50) | 0.846 (0.815 to 0.873) | 10.03 (8.86 to 11.24) | 0.124 (0.108 to 0.140) | 8.9 | 3.5 |

Against B2 on the same images (ΔE00, paired): B0 -3.97 (-5.71 to -2.30), 74% of images better; B1
+1.57 (+0.67 to +2.53), 34%; agent -4.56 (-5.98 to -3.21), 82%; Wilcoxon p below 0.01 for all three
(`results/dev_stats.csv` has every system and metric).

The two fixed edits to hold the agent against. The second is the agent's own first step, so only what
is left above it is the loop's work.

| Fixed edit | PSNR (dB) ↑ | SSIM ↑ | ΔE00 ↓ | LPIPS ↓ | s/image | Model calls/image |
|---|---:|---:|---:|---:|---:|---:|
| B1 at alpha 0.25 | 20.26 (19.18 to 21.36) | 0.838 (0.808 to 0.864) | 10.04 (8.88 to 11.22) | 0.136 (0.120 to 0.151) | 0.09 | 0 |
| `moment_match` at 0.25, the agent's start | 20.30 (19.23 to 21.38) | 0.843 (0.812 to 0.870) | 10.04 (8.88 to 11.26) | 0.124 (0.110 to 0.140) | 0.09 | 0 |

Kept from week 3, with the old score: its agent (ΔE00 10.42) and a control with no VLM, the best of
24 fixed edits by the critic (10.55). The week 4 agent without measured slider directions scores 10.10.

| ΔE00 by images | B0 | B1 at 0.25 | Start alone | Agent | Week 3 agent |
|---|---:|---:|---:|---:|---:|
| tuning, 1 to 25 | 10.63 | 10.27 | 10.28 | 10.30 | 10.35 |
| held out, 26 to 50 | 10.61 | 9.80 | 9.81 | 9.77 | 10.49 |

**What this says.**

- **The loop adds nothing measurable.** Against its own start the agent is 0.01 ΔE00 better (paired
  95% interval -0.07 to +0.08). It changed the start on 15 of 50 images: 9 better, 6 worse.
- The agent is ahead of no edit by 0.59 ΔE00 (0.00 to 1.17), only just, and all of it comes from the
  fixed low-strength match. B1 at 0.25 is level with it.
- Taking each slider's direction from the measured numbers helps a little and costs fewer calls, but
  the gain (0.07 ΔE00, -0.13 to 0.33) is within noise.
- It beats B2 by 4.56 ΔE00 (3.21 to 5.98), mainly because it edits far less.
- Held out is not a clean confirmation: the start and its strength were chosen on ids 1 to 25, but
  their numbers on ids 26 to 50 were already known.
- The reference statistics barely say which way to edit (week 3: the style term does not correlate
  with closeness to the expert). Picking the best of 24 edits *with the expert's image*, an oracle no
  system may use, would score 7.05, so the tools are not the limit.
- **For the team:** learning the expert's change from the references' before and after pairs may be
  what it takes. Today's setting rule forbids that, and we have not tested it.

**Instruction edits** work only sometimes, and **the loop does not verify them**: the VLM judge cannot
tell a good edit from a broken one (of four MagicBrush dev examples one was right, one partial, one
weak and one wrong, and the week 4 judge accepted all four). The result is therefore always labelled
"best attempt, please check": look at it before using it. Pixels outside the mask are byte-identical.
**Full resolution:** on 12 photos of about 10 megapixels the result keeps the original's fine detail
(correlation 0.98, against 0.26 for enlarging the small result).

Details are in [docs/decisions.md](docs/decisions.md); per-image numbers in `results/`
(`dev_table.csv`, `dev_paired.csv`, `dev_stats.csv`); the worst cases in
[docs/error-analysis.md](docs/error-analysis.md); week 3's failures in
[docs/failures-week3.md](docs/failures-week3.md), the thresholds in
[docs/thresholds.md](docs/thresholds.md).

## Week 5 results (dev)

**Ablations**, first 20 dev ids, K = 5, one change each against the agent in use. Means with 95%
bootstrap intervals; `p` is a paired Wilcoxon on ΔE00; "wins" is the share of images strictly better;
"edited" counts images where the loop returned an edit beyond its start (`results/ablation.csv`).

| Removed or changed | ΔE00 ↓ | PSNR ↑ | LPIPS ↓ | wins vs B2 | ΔE00 minus full agent | p vs full | calls | edited |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| no edit (B0) | 9.67 (7.99 to 11.52) | 20.21 | 0.129 | 80% | +0.10 (-0.82 to +1.09) | 0.93 | 0 | - |
| single pass (B2) | 16.39 (14.36 to 18.55) | 15.63 | 0.252 | - | +6.82 (+4.67 to +9.16) | <0.001 | 1 | - |
| **full agent** (no region tool offered) | 9.57 (8.23 to 10.96) | 20.50 | 0.126 | 85% | - | - | 3.25 | 5 |
| start alone, no loop | 9.51 (8.12 to 10.95) | 20.55 | 0.127 | 85% | -0.06 (-0.22 to +0.04) | 0.50 | 0 | - |
| single round, no critic | 10.12 (8.55 to 11.70) | 20.17 | 0.130 | 90% | +0.55 (-0.17 to +1.26) | 0.18 | 1 | 17 |
| numeric critic only (no judge) | 9.56 (8.19 to 10.97) | 20.55 | 0.127 | 85% | -0.02 (-0.17 to +0.11) | 0.89 | 1.75 | 4 |
| VLM critic only (no hard limits) | 9.71 (8.29 to 11.14) | 20.36 | 0.129 | 85% | +0.14 (-0.13 to +0.46) | 0.35 | 4.40 | 3 |
| `region_match` start alone | 9.82 (8.34 to 11.32) | 20.31 | 0.145 | 90% | +0.25 (-0.49 to +1.00) | 0.60 | 0 | - |
| agent starting from `region_match` | 10.12 (8.45 to 11.80) | 20.23 | 0.137 | 90% | +0.55 (-0.23 to +1.41) | 0.35 | 3.65 | 10 |
| agent without steering | 9.63 (8.24 to 11.02) | 20.48 | 0.127 | 85% | +0.05 (-0.04 to +0.19) | 0.50 | 3.65 | 2 |
| words for reference numbers (no steering) | 9.76 (8.26 to 11.32) | 20.40 | 0.128 | 85% | +0.18 (-0.18 to +0.74) | 0.92 | 4.60 | 1 |

Against B2 every other row has p < 0.001. The rows "start alone", "numeric critic only" and "agent
without steering" differ from the full agent on only 5 of 20 images (6 for "VLM critic only" and
"words"), so "no measurable effect" means that too few images changed to tell, not that they are
equal. Apart from B2, no difference from the full agent is significant in ΔE00; this holds for ΔE00
only (on LPIPS, `region_match` start alone is worse, p = 0.012). What the rows say:

- **No part of the loop has a measurable effect.** The start alone scores no worse on average than
  the whole agent, and on these 20 images even no edit is only 0.10 behind.
- **The judge shows no gain**: without it the mean is no worse, with about half the calls.
- **Without the critic** the one planned edit changes 17 of 20 images and is worse on average
  (+0.55), though within noise.
- **Region matching does not help** as a start, with or without the loop.
- A described look instead of numbers is not measurably different (+0.13 against the agent without steering,
  -0.36 to +0.74).

**Experiment 1 on dev, K = 1, 3, 5, 10 references** (ΔE00, mean with 95% bootstrap interval;
`results/exp1_k_sweep.csv` has PSNR, LPIPS, p values and win rates). Test ids not run.

![Colour error against the number of references](results/k_sweep.png)

| First 20 dev ids | K = 1 | K = 3 | K = 5 | K = 10 |
|---|---:|---:|---:|---:|
| B1 histogram match | 19.40 (16.21 to 22.90) | 17.85 (15.19 to 20.62) | 17.17 (14.66 to 19.96) | 16.86 (14.55 to 19.42) |
| B2 single VLM call | 16.28 (13.66 to 19.30) | 15.77 (13.64 to 18.12) | 16.39 (14.36 to 18.55) | 15.56 (13.20 to 18.12) |
| agent's start alone | 10.13 (8.69 to 11.56) | 9.75 (8.46 to 11.06) | 9.51 (8.12 to 10.95) | 9.45 (8.06 to 10.87) |
| agent | 11.07 (9.21 to 13.00) | 10.10 (8.79 to 11.38) | 9.57 (8.23 to 10.96) | 10.00 (8.56 to 11.51) |
| agent minus its start | +0.94 (0.13 to 1.97) | +0.36 (0.08 to 0.69) | +0.06 (-0.04 to 0.22) | +0.55 (-0.18 to 1.37) |

- Agent and start beat B2 at every K (p < 0.001 on these 20).
- **The loop helps at no K.** It was worse on average at every K, but on 20 images with half or more
  unchanged, no single K is conclusive after correcting for four tests.
- More references help B1 and, a little, the start. Beyond 5 little changes.
- On all 50 dev ids: B1 19.78, 16.76, 16.16, 16.09 and the start 10.60, 10.25, 10.04, 10.05.

- **Experiment 1 on the frozen test split** (first 100 FiveK test ids, `results/exp1_k_sweep_test.csv`,
  `results/k_sweep_test.png`, ΔE00 mean with 95% bootstrap CI):

![Test-split colour error against the number of references](results/k_sweep_test.png)

| First 100 test ids | K = 1 | K = 3 | K = 5 | K = 10 |
|---|---:|---:|---:|---:|
| B0, no edit | 9.58 (8.77 to 10.46) | 9.58 (8.77 to 10.46) | 9.58 (8.77 to 10.46) | 9.58 (8.77 to 10.46) |
| B1, histogram match | 19.99 (18.50 to 21.59) | 16.62 (15.50 to 17.79) | 15.82 (14.77 to 16.90) | 15.20 (14.26 to 16.17) |
| B2, single VLM call | 16.89 (15.57 to 18.32) | 15.27 (14.11 to 16.45) | 14.51 (13.53 to 15.52) | 13.79 (12.89 to 14.72) |
| agent's start alone | 9.55 (8.83 to 10.33) | 9.17 (8.47 to 9.94) | 9.07 (8.39 to 9.83) | 8.98 (8.28 to 9.75) |
| **agent** | 10.66 (9.82 to 11.54) | 9.30 (8.59 to 10.05) | 9.11 (8.42 to 9.85) | 9.00 (8.34 to 9.72) |

- At K = 5 the loop adds nothing over its first step (9.11 vs. 9.07), and at K = 1 it measurably
  worsens test quality (+1.11 ΔE00 over start alone).

**Experiment 2, MagicBrush instruction edits**, first 30 dev turns (`results/exp2_summary.csv`) and
all 150 frozen test turns (`results/exp2_summary_test.csv`, with intervals). L1, L2, CLIP-I and DINO
are against MagicBrush's target; leakage is mean Lab change outside its mask; "judged done" is the
VLM's mark of 4 or 5.

| System (150 test turns) | L1 ↓ | L2 ↓ | CLIP-I ↑ | DINO ↑ | CLIP in mask ↑ | leakage ↓ | judged done |
|---|---:|---:|---:|---:|---:|---:|---:|
| no edit | 0.045 | 0.017 | 0.936 | 0.905 | 0.245 | 0.00 | 17% |
| single editor pass | 0.088 | 0.034 | 0.908 | 0.850 | 0.254 | 9.81 | 26% |
| ground, edit, judge, retry | 0.051 | 0.020 | 0.937 | 0.903 | 0.250 | 1.44 | 30% |

Dev sample (30 dev turns, `results/exp2_summary.csv`):

| System | L1 ↓ | L2 ↓ | CLIP-I ↑ | DINO ↑ | CLIP in mask ↑ | leakage ↓ | judged done | s/turn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| no edit | 0.042 | 0.015 | 0.921 | 0.886 | 0.241 | 0.00 | 23% | 0 |
| single editor pass | 0.074 | 0.026 | 0.904 | 0.841 | 0.262 | 7.52 | 30% | 3.6 |
| ground, edit, judge, retry | 0.049 | 0.018 | 0.929 | 0.895 | 0.255 | 1.45 | 30% | 19.7 |

- Against one editor pass the loop is closer to the target (L1 better on 93% of turns, p < 0.001) and
  leaks far less, because it edits only inside a mask.
- The agent returned the photo unchanged on 9 of 30 turns (2 named no target, on 7 no attempt
  passed), and these count in that 93%. On the 21 changed turns it still beats the single pass on 95%
  (L1), but it is closer to the target than doing nothing on only 3 of those 21 (L2: 4, CLIP-I: 13,
  DINO: 10).
- **That is not the same as editing better.** Doing nothing has the lowest L1 and L2, CLIP inside the
  mask is no higher than for the single pass, and judged success is the same.
- **The judge is not a measure here**: it calls 23% of *unchanged* photos done. It is also the model
  that picks the loop's attempt. The loop does not verify instruction edits.
- CLIP-T is not computed (the data carries no caption of the target). On the 150 frozen test turns
  (table above), agent vs. single-pass success (30% vs. 26%, p = 0.29) is not a reliable difference,
  and the judge still marks 17% of unchanged test photos as done.

**Experiment 3, a reference look plus an instruction**, 30 Unsplash photos, 5 "sunset" references, no
ground truth (`results/exp3_unsplash/`). Means with 95% bootstrap intervals; the marks (1 to 5) are from
an independent local judge, `ministral-3:8b`.

| System | style distance ↓ | edit size | instruction done ↑ | style match ↑ | naturalness ↑ | s/photo | model calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| no edit | 0.396 (0.298 to 0.502) | 0 | 1.17 (1.03 to 1.33) | 1.07 (1.00 to 1.17) | 4.40 (4.07 to 4.70) | 0 | 0 |
| single pass | 0.173 (0.108 to 0.249) | 30.8 | 1.97 (1.60 to 2.40) | 1.60 (1.37 to 1.87) | 3.37 (3.07 to 3.70) | 14.4 | 1 |
| agent | 0.189 (0.121 to 0.267) | 17.6 | 1.97 (1.53 to 2.47) | 1.50 (1.23 to 1.80) | 3.90 (3.50 to 4.30) | 61.8 | 6.4 |

- **No measurable difference in the look or in the instruction.** Agent minus single pass: style distance
  +0.016 (-0.064 to +0.091, p = 0.60; the agent is closer on 15 of 30), although the agent's own critic
  minimises that number; instruction done 0.00 (-0.33 to +0.33); style match -0.10 (-0.33 to +0.13).
- **The agent changes the photo less** (edit size smaller on 29 of 30) and is marked more natural: +0.53
  (0.13 to 0.93, p = 0.018, one of three marks tested, so weak evidence). The untouched photo is marked
  most natural of all, so part of this is simply editing less.
- **It costs about four times the time** (RTX 4060 Laptop, 8 GB). The single pass is slightly too fast
  here: on 2 photos its VLM answer came from the cache; without those two it is 15.1 s against 62.7 s.
- **The judge cannot rank the pairs.** With A and B swapped it changed its choice on 24 of 30 pairs, so
  those count as ties; of the other 6 the agent won 1 and the single pass 5. Its win rate for the
  agent, 0.43 (0.35 to 0.50), is not evidence for either side. That leaves the question to people, below.
- Marks for the instruction are low for both (below 2 of 5). On 3 of 30 photos the agent's edit step
  returned nothing usable and only the look was applied.
- **Routing:** left alone, the router would have chosen "instruction" on 30 of 30 requests and dropped the
  reference look. The agent was told to do both parts, so this table does not show that fault.

**Human study**: 12 people outside the team, 20 blind A/B pairs each, on stock photos
(`results/human_pairs.csv`, `results/human_summary.csv`). "Which one carries out the request better?"

| Answers | agent chosen | photos won: agent | single pass | split | Wilcoxon p (photos) | A picked |
|---:|---:|---:|---:|---:|---:|---:|
| 240 | 33% (16% to 51%) | 6 | 14 | 0 | 0.069 | 55% |

- **No evidence that the agent is better; people lean towards the single pass**, but the interval still
  holds 50% and p is above 0.05, so the lean is not significant.
- The interval is wide because people agree with each other: on 14 of 20 photos at least 11 of 12 chose
  the same result (the agent lost 8 photos 0 to 12 and won 2 of them 12 to 0). More people would not
  narrow it much, more photos would.
- *Observation, not a tested result:* on six of the photos the agent's edit step returned nothing, so
  only the look was applied. On five of those it got 1 of 60 answers; on the sixth the single pass had
  replaced the building, and the agent got 11 of 12. It also won where the single pass missed the thing
  to edit (garage door, cup, water).
- On the 22 photos of this set the numbers repeat the first run (`results/exp3_own/`): style distance
  0.263 against 0.238 (+0.024, -0.080 to +0.144), 63 s against 15 s, and the router alone would have
  chosen "instruction" on 22 of 22. The independent judge was not run on them.

**Cost** on 5 dev images with an empty VLM cache (`results/cost.csv`; other jobs may have shared the
GPU):

| System | s/image | VLM calls | prompt tokens | output tokens | this process, peak GB | Ollama model GB |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 0.02 | 0 | 0 | 0 | 0 | 0 |
| B1 | 0.11 | 0 | 0 | 0 | 0.39 | 0 |
| B2 | 5.2 | 1 | 1752 | 239 | 0.39 | 5.35 |
| Agent | 12.5 | 3.2 | 5489 | 371 | 0.42 | 5.35 |
