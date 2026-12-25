# Final notebook: outline

Target file: `notebooks/final.ipynb` (name is a suggestion). It reads results from disk and shows them.
It must not make VLM calls or train anything.

**Rules**
- Every number and figure is loaded from a file in `results/`, `traces/` or `docs/figs/`, written by
  the script named below. No hand-typed numbers.
- Runs top to bottom with no GPU and no Ollama, using small committed files. Datasets stay out of git.
- Each section: one sentence of purpose, then one sentence of what it shows.
- **[HUMAN]** = a person must do it; the notebook only displays the result.

**Repo references** (README layout): `src/agent` (A), `src/tools` (B), `src/eval` and `app` (C),
`configs`, `scripts`, `splits`, `results`, `traces`, `tests`, `docs`.
Script names marked **(proposed)** do not exist yet.

---

## 0. Title, abstract, team
- Title, the three team members from `docs/proposal.md`, one-paragraph abstract (problem, loop,
  three experiments, headline result, one honest limit).
- **[HUMAN]** abstract wording, written by the agent lead and reviewed by all.

## 1. Problem and system
- Figure: the loop diagram from the mermaid block in `docs/proposal.md`, exported to `docs/figs/loop.png`.
  Export method is **unsure**; if mermaid CLI is missing, draw it and say so.
- Table of tools (`hist_match`, `moment_match`, `param_edit`, `ot_transfer`, plus any MVP tools).
  Source: `src/tools` docstrings (proposed: `scripts/export_tool_table.py`).

## 2. Data, licences, splits
- Table: dataset, counts (dev, test, references), licence, use. Source: `docs/data.md`, `splits/`.
- Text: chosen expert, seed, K values, the single sRGB rendering from `docs/data.md`.
- Output of `tests/test_splits.py`: test and reference sets do not overlap (summary line only).
- **[HUMAN]** the data owner checks the licence wording.

## 3. Metric validation
- Table: PSNR, SSIM, ΔE00, LPIPS on sanity pairs (identical, known shift, known blur): expected, measured, pass.
  Source: `tests/test_metrics.py` (proposed: `scripts/metric_sanity.py`).
- One sentence per convention: white point, SSIM settings, LPIPS backbone, resize rule.
- Limit: these catch broken pipelines, not wrong judgements of quality.

## 4. Colour tools
- Grid: input, reference, each tool at alpha 0.5 and 1.0, for three photos.
  Source: `scripts/render_tool_grid.py` (proposed), output `docs/figs/tools_grid.png`.
- Failure image: `hist_match` at alpha 1.0 with a high-contrast reference (used again in section 6).
- Summary line of the all-black and all-white input tests.

## 5. Style profile and critic diagnostics
- Box plots of style distance, content change (LPIPS, edge SSIM) and clipped pixels for B0, B1 and the
  expert target, on dev. Source: `results/diagnostics_dev.csv` from `scripts/critic_diagnostics.py` (proposed).
- Threshold table with the chosen values and reasons: `docs/thresholds.md`. Say they were tuned on dev only.
- Limit: 50 dev images, one expert.

## 6. Critic failures (fooling the critic)
- Pairs of results: better style score, failed content gate, both scores shown. Source: `traces/`
  and the fixed example from the section 8 tests.
- Table: how many dev results pass on style alone versus the full gate. Source: `results/gate_ablation.csv` (proposed).

## 7. VLM choice and reliability
- Table from `docs/decisions.md`: model, valid JSON, seconds per call, VRAM. Source: `scripts/bench_vlm.py`
  output saved to `results/vlm_bench.csv`.
- Planner reliability on the dev images: valid JSON out of N, and how many different settings the
  three-prompt test produces (before and after the prompt fix).
- Limit (state it): the bench used unrelated photos. It shows valid JSON, not good answers.
- Rejected options, one line each: Qwen3-VL 8B (thinking build), Inkling 2 Mini, Qwen3.8-27B, Inkling 2 Small.

## 8. The loop: a worked trace
- Readable trace of one run, round by round: tool, settings, diagnostics, critique, decision.
  Source: `traces/<run_id>.json`, printed by the trace logger (Week 3, proposed: `src/eval/trace_print.py`).
- Plot: score per round and the stop reason.
- Table of stopping-rule tests (accepted, stalled, budget, best-so-far): `tests/test_loop_stopping.py`, fake critic.

## 9. Baselines on dev (Gate G2)
- Table: B0, B1, B2, agent on the 50 dev images. Columns: PSNR, SSIM, ΔE00 (mean and 95th percentile),
  LPIPS, seconds, VLM calls. Source: `scripts/run_experiment.py --config configs/exp1_b0.yaml` (and b1, b2,
  agent), output `results/dev_table.csv`.
- Cost table: GPU memory and tokens per image. B2 must use the same prompt as the agent's first round.

## 10. Experiment 1: FiveK, K = 1, 3, 5, 10
- Plot: quality against K with 95% bootstrap intervals. Source: `results/exp1_k_sweep.csv`; plot by
  `scripts/plot_k_sweep.py` (proposed).
- Table: test subset (100 to 250 images) per K, rows B0, B1, B2, agent.
- Paired Wilcoxon against B2 per K, and per-image win rate. Source: `src/eval/stats.py` (proposed).
- Visual: expert retouch next to agent and B2 output for three test photos.
- Limit: closeness to one expert, not general quality.

## 11. Critic versus ground truth
- Scatter: critic score against true ΔE00 and PSNR to the expert target, one point per test image.
- One sentence with Spearman correlation and its interval. Source: `results/critic_vs_truth.csv` (proposed: `scripts/critic_vs_truth.py`).
- If the correlation is weak, say the loop may optimise something other than the target.

## 12. Experiment 2: MagicBrush instruction edits
- Table: single-pass editor against the agent on L1, L2, CLIP-I, DINO, CLIP-T, leakage outside the mask,
  VLM-judged success. Source: `results/exp2_magicbrush.csv`.
- Figure: "make the umbrella blue": input, mask, single-pass output, agent output.
- Leakage: near zero on masked edits, high on the deliberately bad edit.
- If `ground` and `local_edit` were cut, show that as a finding with the reason and no invented numbers.

## 13. Experiment 3: Unsplash compound requests
- Table: style distance and VLM judge per system. The judge must be from a different model family from the
  critic; **unsure** which model until the team picks it. Caption states it.
- **[HUMAN]** pairwise study: at least 10 people, 20 pairs each, randomised order, consent line on the form.
  Win rates with confidence intervals from `results/human_pairs.csv`. If fewer than 10 people answered, say so.
- Image grids of the compound requests with their instruction text.

## 14. Ablations
- One row per removed idea: no critic (1 round), numeric-only critic, VLM-only critic, no region tools,
  text description instead of reference statistics, 1 to 4 rounds, `sdedit` with and without guidance
  (only if built), small against larger VLM on 30 images.
  Source: `configs/ablation_*.yaml`, overnight runs, `results/ablation.csv`.
- Columns: PSNR, ΔE00, LPIPS, seconds, VLM calls, with bootstrap intervals.
- A row that changes nothing is reported as a finding. A run that did not happen is "not run", with the reason.

## 15. Error analysis
- Worst 10% by ΔE00, counts per class: reference mismatch, segmentation error, critic misjudgement, tool limit.
  Source: `docs/error-analysis.md`, `results/error_labels.csv`.
- **[HUMAN]** each member labels one third. Agreement measure only if the team has time (**unsure**).
- Eight cases with images, at least three failures. Source: `results/cases/`, exported from `app`.

## 16. Failure log from the first run
- From `docs/failures-week3.md`: failure, fix, owner, fixed before freeze or not. Do not hide early failures.

## 17. Full-resolution transfer
- ΔE00 between the downsampled output and the accepted low-resolution result (small).
- High-frequency energy outside the mask, original against output (preserved).
  Source: the full-resolution module in `src/tools` (B) and `tests/test_fullres.py`.
- 100% crop, original and output.

## 18. Demo and trace viewer
- Screenshot of the three-pane Gradio viewer from `app`. **[HUMAN]** taken by hand.
- Note that the demo uses cached traces for every input, so it needs no network.

## 19. Honest limits (required)
Plain bullets, each with its evidence:
- One expert on FiveK: closeness to that expert, not general quality.
- Metrics reward matching a target; a timid edit can score well.
- 9B local VLM, judged by humans only in the study (if run).
- Thresholds set on 50 dev images.
- One laptop (RTX 5080, 16 GB); timings do not transfer.
- Every experiment or ablation not run, listed.
- Judge model's own biases.

## 20. Cost and reproducibility
- Table: seconds, VLM calls, tokens, GPU memory per system. Source: `results/cost.csv`.
- One command per table, from the README. Record the `uv.lock` state and the tag `qwen3.5:9b`.

## 21. Team contributions **[HUMAN]**
- Written by each person, backed by the git log and `CONTRIBUTIONS.md`. The notebook may link to them only.

## 22. References
- Works named: MIT-Adobe FiveK, MagicBrush, JarvisArt, JarvisEvo, Reinhard colour transfer, optimal-transport
  colour transfer, bilateral guided upsampling, LPIPS, ΔE00, InstructPix2Pix, CLIP, SSIM, PSNR.
- **[HUMAN]** verify each venue, year and author list against the paper. **Unsure** of these details; do not cite from memory.

---

## Needs a human (summary)
Abstract (0), licence check (2), pairwise study (13), error labels (15), demo screenshot (18),
contribution statements (21), citation check (22).

## May be cut (Week 4 order)
`sdedit` rows (14), `ground` and `local_edit` (12), `region_match` (1, 4). If cut, keep the section,
state the reason and the date.
