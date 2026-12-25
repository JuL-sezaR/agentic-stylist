# Decisions

## VLM backbone: `qwen3.5:9b` through Ollama (week 1)

Tested on an RTX 5080 Laptop GPU (16 GB), Ollama 0.40.21, with `scripts/bench_vlm.py`
(10 prompts: describe, choose settings, judge an edit; 1 to 3 images each).

| Model | Valid JSON | Average per call | VRAM |
|-------|-----------:|-----------------:|-----:|
| `qwen3.5:9b` (Q4_K_M) | 10/10 | 3.8 s | 5.8 GB |
| `qwen3-vl:8b` (Q4_K_M) | 9/10 | 18.3 s | 6.6 GB |
| Inkling 2 Mini (Unsloth UD-Q2_K_XL), stop strings fixed | 9/10 | 27.9 s | 9.7 GB |

The averages in this table include the failed calls, which ran long, so the 9/10 rows look slower
than their successful calls were. `bench_vlm.py` now averages successful calls only. The Inkling
row also needed a local `stop` option that the committed script does not set (see below).

**Why:** valid on every prompt, about five times faster than the next, and it leaves about 8.7 GB
for the other models (14.5 GB free minus 5.8 GB). Apache 2.0. Pulled from the official Ollama
library, model id `6488c96fa5fa` (check with `ollama list`).

**Not chosen:**
- `qwen3-vl:8b`: this tag is a thinking build and ignored `think: false`; on the failed prompt it
  reasoned until the context was full and returned nothing.
- Inkling 2 Mini (26B): slower by about 7 times, one prompt ran out of the 8192-token context while
  reasoning, and it takes about 4 GB more VRAM. See below.
- Qwen3.8-27B: 55.6 GB at full precision. No quantized build was tested.
- Inkling 2 Small: 594B parameters (394 GB), cannot run locally.
- Unquantized Qwen3-VL-8B through `transformers`: 17.5 GB of weights, more than the GPU holds.

**Found on the way:** Ollama's `format` fixes the JSON shape but not number limits (7/10 valid for
`qwen3.5:9b`, out-of-range values). `ask()` therefore also puts the schema in the prompt.

**Not shown by this test:** whether the answers are good. The images were unrelated sample photos.
`qwen3.5:9b` also returned the same exposure, contrast and saturation for three different
settings prompts, so week 2 (B2 on 10 dev images) must check that it reacts to the images.

### Inkling 2 Mini check

**Build:** `hf.co/unsloth/Inkling-2-Mini-GGUF:UD-Q2_K_XL` (9.1 GB plus 0.6 GB vision file). No
official build fits this GPU (official weights 19.5 GB, Ollama library tags 19 to 20 GB), so this is
a third-party quantization, an exception to the official-repos rule. It was the comfortable choice
with about 14.5 GB of VRAM free; the next one considered, UD-IQ3_XXS, is 11.7 GB.

**As downloaded it scored 0/10:** every reply was empty, because the imported stop strings include
`<|content_text|>`, which ends the reply at the first token. The row above was measured with
`"stop": ["<|content_model_end_sampling|>"]` added to the request options. `ask()` does not set this.

**Reasoning cannot be turned down here:** `think: false` had no effect and `think: "low"` was
rejected (HTTP 400).

Higher-precision quantizations and a larger context were not tested.

## Baselines and runner (week 2)

- **References** are expert C's retouches of reference-pool photos (`srgb/expert_c/`, the first K = 5
  ids of the split). That is the look to copy. The target's own retouch is read only after a system
  has answered, to score it.
- **B1** is `hist_match` at full strength (alpha 1): classic colour matching, with no tuning.
- **B2** is one call. The model sees the photo and the first 3 references, at most 448 px on the long
  edge, and reads Lab statistics of the photo and of all 5 references pooled. It returns 1 to 3 tool
  calls, applied in order. Prompt: `configs/prompts/b2.txt`.
- **An invalid B2 reply means no edit**, is counted in the `valid` column, and is cached
  (`ask(..., keep_invalid=True)`): with temperature 0 a re-run would only repeat it. A reply cut off
  at the context limit is different: it raises before the cache write, so it is not cached and costs a
  call again on a re-run (none happened in week 2: 50 of 50 replies were valid).
- **Cost columns:** `seconds` covers building the style profile and running the system, after the
  models are loaded. `model_calls` is the number of VLM answers a system needs; `new_calls` is how
  many of them were really requested in that run.
- **Tool ranges** are in `src/tools/schemas.py`; the tools refuse values outside them.
- **Critic diagnostics** (`src/eval/diagnostics.py`): style distance is the sliced Wasserstein-1
  distance in Lab over 64 fixed random directions (20480 pixels each side); content change is LPIPS
  and the SSIM of Sobel edge maps of lightness against the input; clipping counts only pixels that
  are at 0 or 255 in the result and were not in the input, because the rendered inputs already clip
  about 1%.

## B2: `presence_penalty` 0 and one prompt revision (week 2)

The model file of `qwen3.5:9b` sets `presence_penalty 1.5` and `ask()` did not override it. A/B on
the first 10 dev images (`scripts/ab_presence_penalty.py`; rule set before the run: more valid
replies wins, on a tie the lower mean ΔE00):

| `presence_penalty` | Valid | Different plans | PSNR | SSIM | ΔE00 | LPIPS | s/image |
|--------------------|------:|----------------:|-----:|-----:|-----:|------:|--------:|
| 1.5 (model file) | 10/10 | 10 | 13.38 | 0.633 | 22.83 | 0.305 | 6.3 |
| 0 | 10/10 | 10 | 12.82 | 0.628 | 21.96 | 0.309 | 4.9 |

`ask()` now sets 0. The difference is small and mixed (ΔE00 favours 0, PSNR and LPIPS favour 1.5),
so it is not evidence that the penalty matters here.

**Both arms edited far too much** (no edit scores ΔE00 10.6 on all 50 dev images): the model
matched the references and then corrected the same difference again with `param_edit`. One prompt
revision says that calls are cumulative and that other scenes explain part of the measured
difference. Same 10 images, `presence_penalty` 0:

| Prompt | Valid | Different plans | PSNR | SSIM | ΔE00 | LPIPS |
|--------|------:|----------------:|-----:|-----:|-----:|------:|
| first | 10/10 | 10 | 12.82 | 0.628 | 21.96 | 0.309 |
| revised (in use) | 10/10 | 10 | 15.67 | 0.714 | 15.75 | 0.255 |

B2 was not tuned further. It still follows `hist_match` with `param_edit` on all 10 images, so the
revision made the settings milder, not the habit different. These 10 images are part of the 50 dev
images of the results table.

Settings are no longer identical across images (the week 1 worry): on all 50 dev images B2 gave 50
valid replies and 49 different plans; exposure ran from -0.8 to +0.5 and temperature from -0.6 to
+0.5 (`param_edit`, 47 images), `hist_match` alpha from 0.4 to 0.8.

## Surprise (week 2): the full-strength baselines lose to no edit

On the dev set B1 and B2 score worse than B0 on every metric (README, Results). The reference photos
show other scenes, so pooled colour statistics carry their content as well as expert C's style, and
copying them fully does harm. At low strength it does not: `hist_match` at alpha 0.25 scores ΔE00
10.04 against 10.62 for no edit (found by the week 2 review; the interval includes zero). See
`docs/thresholds.md` before using the style distance as a score.

## The agent loop (week 3)

- **Loop** (`src/agent/loop.py`): each round the planner picks one call, the tool runs on the best
  image so far (the input at first), the numeric critic checks the result against the *input*, and
  the judge looks at it if it passed the limits. A rejected move is never built on. The planner is
  told what was tried, why it lost, and may answer `no_change`.
- **One score** (`src/eval/critic.py`): minus the style distance minus 0.5 x (mean Lab change / 10).
  It ranks results for best-so-far, decides stalling and picks what is returned. No edit is always a
  candidate and always eligible.
- **Style distance:** 5th, 50th and 95th lightness percentiles, lightness spread, mean chroma and,
  at half weight, mean b. The target is the references' median; a difference inside their typical
  leave-one-out deviation counts as zero, and getting closer than that earns nothing.
- **Hard limits:** content LPIPS, edge SSIM, new clipping and lightness rank order
  (`docs/thresholds.md`). A result over any limit is never returned, whatever the judge says.
- **Stops:** `accepted` (style distance at most 0.05 and the judge does not object; an input that is
  already there is returned with no model call), `stalled` (2 rounds gaining less than 0.02),
  `round_budget` (4), `call_budget` (8 planner and judge requests), `planner_done` (`no_change`).
- **Judge:** it can only veto acceptance. It never changes the score or saves a result that failed
  a limit, and an unreadable reply is no veto. The bar (style_match >= 2, naturalness >= 3) was set
  so that expert C's own retouches of dev ids 1 to 10 pass; with a bar of 4 the judge vetoed them
  all. Its `style_match` gave 2 to the expert, to B1 and to untouched photos alike, so it carries
  almost no information about style.
- **Tuning:** `EDIT_WEIGHT` 0.5 and `TOLERANCE_SCALE` 1.0 were checked on dev ids 1 to 25 against
  expert C (`scripts/calibrate_critic.py`, `results/critic/calibration.csv`): they are the best of
  24 settings there. Ids 26 to 50 are held out. The differences between good settings are within
  noise. The content and clipping limits are the week 2 ones, read off all 50 ids, so the held-out
  half is not fully clean; the style scales and weights were fixed by hand and not tuned.
- **Critic against the expert** (`results/critic/correlation.csv`, `results/critic_vs_truth.png`):
  the week 2 sliced distance has a mean per-image Spearman correlation of -0.11 with closeness to the
  expert (wrong sign), the new score +0.42 (+0.47 held out). The style term alone is still -0.08:
  **the correlation comes from the edit-size penalty, not from the references.**
- **`grid` control:** the best eligible of 24 fixed tool calls and no edit, ranked by the same score,
  no VLM. **`b1_low`:** `hist_match` at alpha 0.25, which is also the best alpha on ids 1 to 25.
- **The agent never sees** the references' unedited originals or any retouch of the photo it edits.
