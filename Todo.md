# Week 1: Setup and proposal

**Roles:** A = Agent lead · B = Vision tools · C = Evaluation and demo

**Goal in plain words:** by Friday, all three of us have the same repo, the same data, the same plan, and the one-page proposal is submitted. Nothing fancy is built yet. This week is about not wasting the next five.

**Gate G1:** proposal approved, repo runs on all three laptops, splits and metrics committed.

---

## Tasks

- [ ] **(All) Create the GitHub repo and folder layout**
  - **What:** one repo with `src/agent`, `src/tools`, `src/eval`, `configs`, `scripts`, `traces`, `docs`. The `data/` folder is git-ignored. Add a README skeleton, `CONTRIBUTIONS.md`, and a requirements file with pinned versions.
  - **Why:** the report needs reproducible runs and an individual contribution statement. A clean structure now saves hours later. Datasets stay out of git because of their licences.
  - **Done when:** all three can clone, install and run a one-line import test.

- [x] **(B) Check the GPU setup**
  - **What:** install a PyTorch build that supports the RTX 50-series (it needs a recent CUDA build, so check PyTorch's install page), run a small CUDA test, and note free VRAM.
  - **Why:** if the GPU stack is broken we find out on day 1, not in Week 4.
  - **Done when:** a script prints the GPU name and free VRAM and runs one tensor operation on the GPU.

- [x] **(C) Dataset download scripts**
  - **What:** scripts for MIT-Adobe FiveK (originals plus expert retouches), MagicBrush and Unsplash Lite. Read each licence and write the terms in `docs/data.md`. Choose ONE sRGB rendering of the FiveK originals and write it down.
  - **Why:** PSNR and colour error only mean something if every experiment uses the same input rendering.
  - **Done when:** running the download script produces the same folder layout on any laptop.
  - Checked on one laptop only, see #3.

- [x] **(C) Make the splits**
  - **What:** for FiveK, pick one expert, a dev set of 50 images, and a test subset of 100 to 250 images. For each test photo, list K reference photos from the same expert that never include the test photo. For MagicBrush, pick 100 to 200 test samples. Save the seed.
  - **Why:** if reference images leak from the test set, our results are fake.
  - **Done when:** split files are committed and a test proves test and reference sets do not overlap.

- [x] **(C) Metrics module with tests**
  - **What:** PSNR, SSIM, ΔE00 (colour difference), LPIPS (perceptual difference). Test them on known pairs, for example identical images must give ΔE = 0.
  - **Why:** these numbers are 30% of our grade. They must be right.
  - **Done when:** `pytest` passes for all four metrics.

- [x] **(A) Choose the VLM backbone**
  - **What:** test candidates on 10 sample prompts. Questions: does it return valid JSON reliably, how fast is it, does it fit in VRAM next to our other models? Candidates: Qwen3-VL-8B (fits the laptop), Qwen3.8-27B (check the quantized size, it is probably too big to share the GPU), Inkling 2 Small (594B parameters, hosted only, cannot run locally). Use only official model repos, not random re-uploads.
  - **Why:** the planner and critic depend on it. We also need to keep API costs at zero.
  - **Done when:** the decision is in `docs/decisions.md` and one function `ask(images, prompt, schema)` returns JSON with a disk cache.

- [ ] **(A, then All review) One-page proposal**
  - **What:** problem, system diagram, datasets, baseline, metrics, timeline. Adapt from the design doc.
  - **Done when:** submitted to the instructor.

- [ ] **(All) Read up, then 10 minutes each at the sync**
  - A: JarvisArt and JarvisEvo (existing agentic retouching systems).
  - B: Reinhard colour transfer, optimal-transport colour transfer, bilateral guided upsampling.
  - C: the MagicBrush paper, LPIPS, ΔE00.

## Notes
- Weekly 30-minute sync: each person says what is done, what is blocked, what is next.
- Commit small and often, with your own name on your commits. We need this for the contribution statement.

# Week 2: Baselines and the evaluation harness

**Roles:** A = Agent lead · B = Vision tools · C = Evaluation and demo

**Goal in plain words:** build the "boring" versions first and score them. The agent has to beat these, so we need their numbers before we build the agent. We also build the machine that runs experiments, so every later run is one command.

**Gate G2:** baselines B0, B1 and B2 run end to end on the 50-image dev set, and the results table is in the README.

---

## What the baselines are
- **B0, no edit:** return the original photo. This is the floor.
- **B1, classic colour matching:** match the photo's colour histogram to the pooled reference images. No agent, no VLM.
- **B2, single-pass VLM:** the VLM looks at the photo and references once, picks tool settings once, and we apply them. No critique, no loop. This is the baseline the instructor requires.

## Tasks

- [x] **(B) Colour tools v1: `hist_match`, `moment_match`, `param_edit`**
  - **What:** `hist_match` matches Lab channel histograms to the references. `moment_match` matches mean and spread. `param_edit` applies exposure, contrast, white balance, saturation and a tone curve. Each takes a strength α from 0 to 1.
  - **Why:** these are the main tools of the whole project. The planner can only reason about knobs that are interpretable.
  - **Done when:** each tool has a unit test and a before/after image saved in `docs/figs/`.

- [x] **(B) Style profile**
  - **What:** a function that takes the reference images and returns their pooled Lab histograms, colour moments and a CLIP embedding.
  - **Why:** this is "the look" in numbers. The critic and tools both use it.
  - **Done when:** `build_style_profile(refs)` returns a saved object, tested on 5 FiveK references.

- [x] **(A) Tool schemas and the B2 baseline**
  - **What:** describe each tool as a JSON schema (name, parameters, ranges). Write the planner prompt. B2 = one VLM call that returns tool calls, then we run them once.
  - **Why:** the same schemas and prompts are reused by the agent in Week 3, so B2 is also a dry run.
  - **Done when:** B2 runs on 10 dev images and produces valid tool calls at least 9 times out of 10 (fix the prompt if not).

- [x] **(A) Response caching**
  - **What:** cache every VLM call on disk, keyed by prompt plus image hash plus model name.
  - **Why:** identical re-runs cost nothing and give identical answers, which makes experiments reproducible.
  - **Done when:** running B2 twice makes zero model calls the second time.

- [x] **(C) Experiment runner**
  - **What:** `python run_experiment.py --config configs/exp1_b1.yaml` loads a split, runs a system, saves output images, a metrics CSV and per-image traces.
  - **Why:** every result in the report comes from this script.
  - **Done when:** it runs B0 on the dev set and writes a CSV.

- [x] **(C) Run B0, B1, B2 on the dev set and make the table**
  - **Done when:** the README has a table with PSNR, SSIM, ΔE00 and LPIPS for each baseline, plus the cost per image (seconds, model calls).

- [x] **(B + C) Critic diagnostics, first pass**
  - **What:** write the measuring functions: style distance (sliced-Wasserstein in Lab and CLIP cosine to the reference centroid), content change (LPIPS and edge SSIM versus the original), clipped-pixel percentage. Compute them on the dev set for B0, B1 and the expert target. Look at the values.
  - **Why:** we need to know what "good" looks like in numbers before choosing thresholds. The expert retouch tells us the target range.
  - **Done when:** a notebook shows the distribution of each diagnostic for B0, B1 and the expert target, and a first guess for each threshold is written in `docs/thresholds.md`.

## Notes
- If B2 is already better than B1, great, but do not tune B2 for hours. A fair baseline is a decent baseline, not a perfect one.
- Write down anything surprising in `docs/decisions.md`. It becomes report material.

# Week 3: The agent loop (global colour path)

**Roles:** A = Agent lead · B = Vision tools · C = Evaluation and demo

**Goal in plain words:** build the loop itself: the planner picks a tool, we run it, the critic measures the result and names what is wrong, and the planner reacts. This week covers photos with a reference look only (the "style" path). Region-aware and instruction edits come next week.

**Milestone:** the loop runs end to end on 10 dev images, stops correctly, and every run leaves a readable trace.

---

## How the loop works (everyone should be able to explain this)
1. **Perceive:** build the style profile and look at the photo.
2. **Plan:** the VLM chooses one tool and its settings.
3. **Act:** run the tool, save the result.
4. **Check:** measure the result (numbers) and ask the VLM judge what is wrong.
5. **Stop or loop:** if accepted, stalled or out of budget, stop and return the best result. Otherwise send the critique and the history back to step 2.

## Tasks

- [x] **(A) Tool registry and planner loop**
  - **What:** a registry where every tool has a name, schema and function. The loop keeps three things: the current image, the best image so far with its score, and the list of actions already tried.
  - **Why:** remembering what was tried stops the agent repeating a move the critic already rejected.
  - **Done when:** the loop runs for up to 4 rounds on one image and logs each round.

- [x] **(A) Stopping rule and best-so-far guard**
  - **What:** stop when (1) accepted, (2) the combined score improves by less than ε for 2 rounds, or (3) 4 rounds or the call budget is reached. Always return the best state seen that passes the hard constraints.
  - **Why:** this is the "clear stopping rule" the brief demands, and it guarantees the loop never returns something worse than it already had.
  - **Done when:** a test with a fake critic proves each of the three stops and the best-so-far return.

- [x] **(C) Numeric critic**
  - **What:** turn the Week 2 diagnostics into one module that returns style score, content score, clipped-pixel percentage and a pass/fail for each. Use the thresholds from `docs/thresholds.md`.
  - **Why:** numbers are the reliable part of the critic. The VLM is not trusted for numbers.
  - **Done when:** the critic returns a JSON report for any (original, result, references) triple.

- [x] **(A) VLM judge and issue vocabulary**
  - **What:** the VLM sees the original, the result and the references, and returns JSON: style_match (1 to 5), naturalness (1 to 5), a list of issues from a fixed vocabulary (too_warm, crushed_blacks, blown_highlights, oversaturated, halo, ...) and one suggested fix.
  - **Why:** a fixed vocabulary lets us map each issue to a tool knob, so the critique changes the next action.
  - **Done when:** valid JSON on 9 of 10 test images.

- [x] **(A + B) Issue-to-knob table**
  - **What:** a table in `docs/issues.md`, for example blown_highlights → lower highlights in `param_edit`, or reduce α, or protect the sky.
  - **Done when:** every issue in the vocabulary has at least one knob, and the planner prompt includes the table.

- [x] **(B) Colour tools v2: `ot_transfer`, tuned strengths**
  - **What:** add sliced optimal-transport colour transfer. Make sure all tools accept strength α and never produce NaNs or out-of-range values.
  - **Done when:** each tool has a test with extreme inputs (all-black image, all-white image).

- [x] **(C) Trace logger**
  - **What:** one JSON file per run: each round's tool, parameters, diagnostics, critique, and the decision to continue or stop.
  - **Why:** the traces feed the demo, the error analysis and the report figures.
  - **Done when:** a small script prints a run as readable text.

- [x] **(All) First full run and a look at the failures**
  - **What:** run the loop on 10 dev images. Open the traces. Write down every way it went wrong.
  - **Done when:** `docs/failures-week3.md` lists the failures and who fixes each one.

- [x] **(C) Compare the loop against B1 and B2 on the 50-image dev set**
  - **Why:** a first honest look. It is fine if the loop is not better yet. We need to know by how much and why.

## Notes
- Keep the VLM prompts in files (`configs/prompts/`), not buried in code. We will edit them a lot.
- If the VLM keeps giving broken JSON, tighten the schema before making the prompt longer.


# Week 4: Region-aware edits, instruction edits, full resolution, demo UI

**Roles:** A = Agent lead · B = Vision tools · C = Evaluation and demo

**Goal in plain words:** add everything that makes the project stand out, then freeze the first complete version. By the end of this week the whole system works, even if it is not polished.

**Gate G3 (MVP):** the loop plus critic is scored on the dev set, instruction edits work, full-resolution output works, and the code is tagged `v0.1-mvp`.

---

## What is new this week
- **Region-aware matching:** the sky is matched to reference skies, skin to reference skin. Plain histogram matching treats the whole picture as one bag of pixels.
- **Instruction edits:** the user types "make the umbrella blue". We find the umbrella, edit only inside its mask, and verify that nothing outside changed.
- **Full-resolution output:** we edit a small version and transfer the colour change to the original, so we never upscale.
- **Demo UI:** a trace viewer so the audience can watch the agent think.

## Tasks

- [x] **(B) `segment` and `region_match`**
  - **What:** segment the photo and each reference into classes (sky, skin, foliage, water, buildings, other). `region_match` matches each class to the same class in the references and falls back to global matching if a class is missing or tiny. Cache the reference segmentations.
  - **Done when:** a before/after image shows different regions treated differently, and a missing-class test passes.

- [ ] **(B) `ground` and `local_edit`**
  - Built, but of four MagicBrush dev examples only one is right; the three-example goal is not met.
  - **What:** `ground` turns a phrase like "the umbrella" into a mask. `local_edit` runs an instruction editor only inside that mask. Start with the MagicBrush-tuned InstructPix2Pix checkpoint, which fits the laptop GPU.
  - **Why:** the mask guarantees the edit cannot leak into the rest of the picture.
  - **Done when:** "make the umbrella blue" works on three MagicBrush examples.

- [x] **(C) Instruction-mode diagnostics**
  - **What:** add CLIP text-image score inside the mask, and mean change outside the mask (leakage). Use MagicBrush's own masks to check them.
  - **Done when:** leakage is near zero on edits that were masked and clearly high on a deliberately bad edit.

- [x] **(A) Routing and the "both" mode**
  - **What:** the planner decides whether a request needs the style path, the instruction path, or both (style first, then edit). Add the instruction-mode issues to the vocabulary: leaked_edit, wrong_object.
  - **Done when:** all three modes run from one entry point.

- [x] **(B) Full-resolution transfer**
  - **What:** after the loop accepts a low-resolution result, fit the colour transform from low-res original to low-res result (a per-image 3D LUT, or a bilateral-grid transform if the edit varies across the image) and apply it to the full-resolution original. For newly generated content in local edits, upsample only the masked region.
  - **Why:** upscaling invents detail. This keeps every original texture.
  - **Done when:** the two checks pass: the downsampled output matches the accepted result within a small ΔE, and high-frequency detail outside the mask is preserved.

- [ ] **(C) Gradio trace viewer**
  - Built; not yet run by a teammate.
  - **What:** three panes: inputs, result (before/after slider plus histograms), and the trace (one card per round with tool, settings, scores, critique).
  - **Done when:** a teammate who did not build it can run it on their laptop and understand what the agent did.

- [ ] **(B, stretch) `sdedit` with optional histogram guidance**
  - **What:** a low-strength SDEdit pass, with a differentiable histogram loss steering the reverse steps.
  - **Why:** it is our "creative look" tool and an ablation. It is the first thing we cut if we are behind.

- [ ] **(All) MVP freeze**
  - **What:** run the full system on the dev set, fix show-stoppers only, tag `v0.1-mvp`.
  - **Done when:** the README has the dev-set table with B0, B1, B2 and the agent, and G3 is reviewed together.

## Notes
- If we are behind on Friday, cut in this order: `sdedit`, then B3, then the human study, then `region_match`. The MVP itself is never cut.
- After the freeze, only bug fixes. New ideas go in `docs/future.md`.


# Week 5: Evaluation, ablations and error analysis

**Roles:** A = Agent lead · B = Vision tools · C = Evaluation and demo

**Goal in plain words:** this is where we earn 30% of the grade. We run the three experiments, remove one idea at a time to see what actually matters, and study where and why the system fails. No new features. If something breaks, fix the bug and re-run.

**Gate G4:** all numbers, tables and figures exist and are saved in the repo.

---

## The three experiments
1. **FiveK, few-shot expert style:** can the system reproduce one expert's look from K reference photos? Target = that expert's real retouch. Sweep K over 1, 3, 5 and 10.
2. **MagicBrush, instruction edits:** compare a single-pass editor against our ground, edit, verify and retry loop.
3. **Unsplash, compound requests:** style plus an instruction, no ground truth. Judged by style distance, an independent VLM judge and a small human study.

## Tasks

- [x] **(C) Experiment 1 (FiveK)**
  - **What:** run B0, B1, B2 and the agent on the test subset for each K. Record PSNR, SSIM, ΔE00, LPIPS, cost per image.
  - **Done when:** a results table and a plot of quality against K.
  - Dev (results/exp1_k_sweep.csv) and 100-image frozen test K-sweep (results/exp1_k_sweep_test.csv, results/k_sweep_test.png) done.

- [x] **(C + B) Experiment 2 (MagicBrush)**
  - **What:** run a single-pass instruction editor and the agent on the test samples. Record L1, L2, CLIP-I, DINO, CLIP-T, leakage outside the mask, and a VLM-judged success rate.
  - **Done when:** a results table with both systems.
  - Dev (30 turns) and frozen test (150 turns, results/exp2_summary_test.csv) done; CLIP-T not computed (no target captions in dataset).

- [x] **(C) Experiment 3 (Unsplash) and human study**
  - **What:** run compound requests on about 30 Unsplash photos. Score with style distance and an independent VLM judge from a different model family than our critic. Build a pairwise form (baseline vs agent, order randomized) and get at least 10 people to answer 20 pairs.
  - **Why:** without ground truth, human preference is the honest check.
  - **Done when:** win rates with confidence intervals.
  - 30 Unsplash photos run and judged (results/exp3_unsplash/). Human study: 12 people, 20 pairs, agent chosen in 33% (16% to 51%) (results/human_summary.csv).

- [ ] **(A) Ablations**
  - **What:** one config per ablation, run overnight: no critic (1 round), numeric-only critic, VLM-only critic, no region tools, text description instead of reference statistics, 1 to 4 rounds, `sdedit` with and without guidance if built, small against larger VLM on a 30-image subset.
  - **Why:** an ablation shows which parts of the system earn their place. A part that does nothing is a finding too.
  - **Done when:** an ablation table with one row per removed idea.
  - Dev table on 20 images (results/ablation.csv). Round sweep (1 to 4) and small-vs-larger VLM not done.

- [ ] **(C) Critic versus ground truth**
  - **What:** on FiveK, compute the rank correlation between the critic's score and the true ΔE and PSNR against the expert target.
  - **Why:** if the loop optimizes something that does not track the target, this number exposes it.
  - **Done when:** one figure plus one sentence in the report.
  - Figure exists (results/critic_vs_truth.png); the report is not written.

- [ ] **(C) Statistics**
  - **What:** bootstrap 95% confidence intervals and a paired Wilcoxon test against B2, per-image win rate.
  - **Done when:** every table in the report has intervals.
  - Dev tables have intervals; the report is not written.

- [x] **(All) Error analysis, split three ways**
  - **What:** take the worst 10% of results by ΔE. Each person classifies a third into: reference mismatch, segmentation error, critic misjudgement, tool limit. Pick eight qualitative cases, including failures.
  - **Done when:** `docs/error-analysis.md` has the counts and the eight cases with images.
  - Finalized `team_label` in `results/error_cases.csv`, updated `docs/error-analysis.md`, and added `scripts/make_error_figs.py` to generate the 8 report figures locally without committing FiveK pixels.

- [x] **(A) Cost table**
  - **What:** per image: seconds, VLM calls, tokens, GPU memory.
  - **Done when:** a table for baseline against agent.

## Notes
- Cache everything. Long runs go overnight; do not babysit them.
- Report negative results honestly. "Guided SDEdit did not help, here is why" scores well.
- Save raw outputs and CSVs in the repo (small files only) so every number can be re-derived.


# Week 6: Report, demo and repo

**Roles:** A = Agent lead · B = Vision tools · C = Evaluation and demo

**Goal in plain words:** turn the results into a 6 to 8 page report, a smooth live demo and a repo that a stranger can run. Nothing new gets built.

**Deliverables:** code repository with README, report (6 to 8 pages), live demo and presentation, individual contribution statement.

---

## Tasks

- [ ] **(All) Report, written in parallel**
  - **Suggested structure and owners:**
    1. Abstract and introduction, problem and why it is agentic (A)
    2. Related work: agentic retouching systems such as JarvisArt and JarvisEvo, classic colour transfer, instruction editing (A)
    3. System: the loop, the tool belt, the critic and the stopping rule (A + B)
    4. Full-resolution transfer and region-aware matching (B)
    5. Experiments, baselines and metrics (C)
    6. Results and ablations (C)
    7. Error analysis and limitations (All)
    8. Conclusion
  - **Done when:** a complete draft exists by midweek, then one person reads it end to end for consistency (same numbers everywhere).

- [ ] **(C) Figures and tables**
  - **What:** the loop diagram, an example trace, the results tables, the K sweep plot, the ablation table, the critic-versus-truth figure and the eight qualitative cases.
  - **Done when:** every figure is referenced in the text and readable in print.

- [x] **(A) README**
  - **What:** what the project is, install steps, how to download data, how to run the demo, the exact commands that reproduce each table, the results summary, and the dataset licences.
  - **Done when:** a teammate clones the repo on a clean folder and reproduces one table by following only the README.
  - Verified from a fresh clone on Linux + RTX 5080 (302 passed, `report_week5.py --split test --first 100` reproduced `results/exp1_k_sweep_test.csv` with zero diff); updated with frozen test-split tables.

- [ ] **(B) Repo cleanup**
  - **What:** remove datasets, API keys and large files, pin package versions, delete dead code, tag `v1.0`.
  - **Why:** leaked keys and committed datasets are the two most common repo mistakes.
  - **Done when:** a search for keys finds nothing, and the repo is small enough to clone quickly.
  - Secret scan clean, zero dataset/cache files tracked, `.git` is 22 MB, dependencies pinned in `uv.lock`; remaining: tag `v1.0` once final PRs and report PDF are merged.

- [ ] **(C) Demo**
  - **What:** rehearse the five-minute script: style only (with the expert's real retouch next to ours), the umbrella instruction, both together on an Unsplash photo, one failure and the critic's diagnosis, and the ablation chart. Keep cached traces for every demo input so it works without the network.
  - **Done when:** two full rehearsals, once on the machine we will present from.

- [ ] **(All) Presentation**
  - **What:** short slides: problem, system, one trace, headline numbers, honest limits. Everyone presents a part.

- [ ] **(All) Individual contribution statements**
  - **What:** each person writes what they built, backed by the commit history and `CONTRIBUTIONS.md`.
  - **Done when:** all three statements are consistent with each other and with the git log.

- [ ] **(All) Submit**
  - **What:** final check of the brief's list: repo with README, report, demo and presentation, contribution statements.

## Notes
- Upload the final report PDF to the GitHub repo (for example in `docs/`) once it is done.
- Do not change any code after the last full run unless you re-run the affected numbers.  
