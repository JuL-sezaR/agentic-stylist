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

## Week 4: what the style path does now

**The week 3 score could not accept a colour correction.** It charged 0.050 per Lab unit of change,
while fixing chroma earns at most 0.023 per unit and warmth 0.011 (found by the week 3 review). This,
not caution, is why 47 of 50 results came back unchanged. Now the loop **starts from `moment_match`
at alpha 0.25** and the cost is what an edit moves **the critic's own statistics** by, measured from
that start (`EDIT_WEIGHT` 0.5), plus 0.02 per 10 Lab units for change that no statistic sees. A
change that goes nowhere cannot repay its cost, and a correction that moves only one statistic towards
the target always does. A slider usually moves several statistics and pays for all of them, so an edit
can close the style gap and still be rejected (week 4 review: 56 of 76 eligible edits that closed it
were). The input is used instead only if the start fails a hard limit. Without a `start` the old score still
applies, so week 3's agent and grid rows can be repeated.

- **Which start.** As fixed edits on dev ids 1 to 25, ΔE00 minus no edit: `hist_match` 0.25 -0.363,
  `moment_match` 0.25 -0.358, `tone_match` 0.25 -0.338. `hist_match` turns smooth skies into visible
  noise (seen on a MagicBrush photo; no dev number shows it), so `moment_match` is used. Ids 26 to 50
  gave -0.80, -0.80 and -0.94, but those numbers were known when the start was chosen, so they are
  **not a clean held-out confirmation**.
- **The gain of the start is a fixed edit, not the agent.** `start_only` and "B1 at 0.25" are kept
  next to the agent; it earns credit only for what it adds to them.
- **Judge veto.** A result the judge rates naturalness 1 is never kept.

**What was tried to make the global agent earn its place** (the review fix above came after a to d):

- **a. `tone_match`** (lightness percentiles only, colour kept): a good fixed edit, above. Kept as a
  tool; not the start.
- **b. Slider directions from the numbers** (`steer: true`, at most two sliders): **kept**, and now the
  default. ΔE00 on ids 1 to 25 goes from 10.39 to 10.30 and on ids 26 to 50 from 9.82 to 9.77, with
  3.5 model calls per image instead of 3.9. Both gains are within noise (all 50: -0.07, -0.33 to
  +0.13), and even so the loop only equals its start (-0.01, -0.08 to +0.07).
- **c. Fixed candidates next to the plan, critic chooses:** dropped. With the week 3 score the critic
  picked worse than always taking the low-strength match (held out 10.03 against 9.67 for
  `tone_match` 0.25), because its style term has no signal among different edits.
- **d. A style term from the statistics that correlate with the expert:** dropped. On ids 1 to 25 no
  statistic has a mean per-image Spearman above +0.013 (dark -0.22 to -0.17, warmth -0.12 to -0.06),
  so there is nothing to build it from.

## Week 4: regions, instructions, full resolution

- **Regions** (`tools/segment.py`, `region_match`): SegFormer's ADE20K names grouped into six
  classes; skin is "person" and skin coloured. Masks are feathered with a guided filter, because a
  plain blur drew halos. A class under 2% of the photo or of the references takes the global match.
  `region_match` is a registered tool that the planner does not offer: it shifts colours inside one
  region strongly (cyan snow on one dev photo), and its edit cannot be repeated by a 3D LUT.
- **Local edits** (`tools/edit.py`): the editor's output is pasted only inside the mask, so pixels
  outside are byte-identical. CLIPSeg grounds the phrase. The pipeline keeps its safety checker,
  which refused 1 of the 50 dev turns.
- **The instruction judge sees the enlarged masked part**, not the whole photo: on whole photos it
  said a ball had turned blue when only a speck beside it had. It still passed weak edits (below).
- **Three dev examples and one more, through the loop:** shirt to blue works (a little red is left);
  plate to blue is partial (the tray under it turned blue too, the mask covered both); a hat on a cow
  is weak (a flat pale shape: the mask leaves no room above the head, and with MagicBrush's own mask
  the same editor draws a good hat); green ball to blue fails (a blue blob on the ball). The week 4
  judge rejected the first two ball attempts and accepted the third, and rated the other three 5/5.
- **The loop does not verify instruction edits.** The judge cannot tell a good edit from a bad one.
  After the week 4 review (5 of 5 real results "accepted, 5/5", 1 of them right) it also asks for
  visible defects and naturalness, the loop stops early only when both marks are at least 4 and
  nothing is named wrong, and whatever comes back is labelled "best attempt, please check", never
  "accepted". This stops the false claim, not the bad edit: the reviewer's one such question gave 3/5
  to all five results, the good one included. A person has to look at every instruction edit.
- **Instruction numbers** (`results/instruction/`, 49 dev turns, MagicBrush's masks): mean Lab change
  outside the mask is 0.0 for masked edits, 1.3 for MagicBrush's target images, 7.5 for the same
  editor without a mask and 16.5 for a deliberately bad edit. CLIP inside the mask barely separates:
  0.243 untouched, 0.258 edited, 0.241 bad; it rose on 34 of 49 masked edits.
- **Routing:** the model is asked for the mode only when references and an instruction are both
  given; with an instruction alone it only names the target. "both" runs style, then the edit.
- **Full resolution** (`tools/fullres.py`, `results/fullres/`): the loops work at 512 px. A global edit
  is a 17-node 3D LUT fitted from the small photo to the small result; a local edit upsamples only
  its region. On 12 dev photos of about 10 megapixels the downsampled global result is ΔE00 0.67
  from the accepted one (the unedited photo already differs by 0.23, two renderings of one file) and
  the fine detail correlates 0.98 with the original's, against 0.26 for enlarging the small result.
  Outside a local edit the detail is untouched (1.000).

## Week 5: ablations, K sweep and statistics

- **Statistics** (`eval/stats.py`): 95% percentile bootstrap over images (10 000 resamples, seed 0),
  paired Wilcoxon against B2, and the share of images strictly better than B2.
- **Ablations** use the first 20 dev ids and change one thing in `agent_start_steer`:
  *single round, no critic*: one planned call on the start, returned unchecked (no hard limit, score or
  judge; the planner still reads the numbers). *Numeric critic only*: the judge is never asked, so it
  cannot veto acceptance or damage. *VLM critic only*: the judge's `style_match + naturalness` (of 10)
  ranks results, no hard limit applies, and "accepted" means 10 of 10; the planner still reads the
  numbers, so this removes the critic's numbers, not all numbers. *Words for reference numbers*: the
  model first describes the references (all K shown), the planner reads that instead of the measured
  table, and steering is off because it needs the numbers; compare it with `agent_start`.
- **No region tools** is the full agent: the planner is not offered one. To measure what they would
  add, `region_match` 0.25 replaces the start (`ablation_region_start`, and `_only` without the loop).
- **K sweep:** B1 and the start alone on all 50 dev ids, B2 and the agent on the first 20, to save
  GPU time; the plot compares all four on those 20.
- **Cost** is measured on 5 dev images with an empty VLM cache (`scripts/measure_cost.py`).

## Week 5: experiment 3

- **Single-pass baseline:** B2 (one VLM call picks the colour settings) and then one pass of the
  MagicBrush editor on the whole photo. It uses the agent's own two models, so the difference is what
  the agent adds: its low-strength start, the critic, the mask and the retries, not a better model.
  These cannot be told apart here; a win may come from the start alone, as in experiment 1.
- **The agent is told to do both parts.** The router gets only the words of the edit and the fact that
  references were given, and it chose "instruction" on 30 of 30 photos. In the first trial the reference
  look was therefore dropped, while the single pass always does both. Experiment 3 keeps the router's target but
  fixes the mode to "both"; the `routed` column says what the router would have chosen. So this measures
  the loop, not the routing: someone who gives references and an edit may get only the edit.
- **Both answer at 512 px**, so that sharpness gives nobody away in the human study.
- **Style distance favours the agent**, whose critic minimises that number, and a low one does not mean a
  good edit (week 2). Read it next to the judge and the people.
- **Judge:** `ministral-3:8b`, because it is not a Qwen model, runs locally (Unsplash photos may not go
  to a hosted model) and is 6 GB. It sees each pair twice with the pictures swapped; only a choice
  that survives counts, the rest are ties. It also marks the untouched photo, which shows how far its
  marks can be trusted.
- **Human study:** stock photos picked by us (`results/exp3_own/sources.csv`), one sheet per pair, the agent is A on half of them, forced choice.
  Pairs whose two results are the same picture are left out and named. The interval of the win rate
  resamples people and photos together, because 200 answers about 20 photos are not 200 independent ones.
- **Result on 30 Unsplash photos** (`results/exp3_unsplash/`, table in the README): no measurable
  difference between the agent and the single pass in style distance (+0.016, -0.064 to +0.091) or in the
  judge's marks for the instruction and the look. The agent edits less, is marked more natural (+0.53,
  0.13 to 0.93) and takes about four times as long.
- **The independent judge is not reliable for pairs:** it changed its choice on 24 of 30 when the pictures
  were swapped, and picked the first picture in 40 of 60 questions. Its pair win rate is reported but is
  not evidence. Its marks do separate the untouched photo from the edited ones (instruction 1.17
  against 1.97), so they are the more usable part.
- **Human study result** (`results/human_summary.csv`): 12 people from outside the team, 20 pairs, 240
  answers. The agent was chosen in 33% (16% to 51%) and won 6 photos against 14 (Wilcoxon p 0.069): a
  lean towards the single pass that is not significant, and no evidence that the agent is better. We
  add no more people now that the result is known, because stopping when it looks right would bias it.
- **Observation from the pictures, not tested:** the agent loses where its edit step gave up (five photos,
  1 of 60 answers) and wins where the single pass missed or replaced the thing to edit. The "return
  nothing when unsure" rule is the first thing to look at if the loop is worked on again.
- **Limits:** one look (sunset), 22 photos chosen by us and not at random, 512 px, and people judged the
  look and the edit in one question, so the two cannot be told apart.
