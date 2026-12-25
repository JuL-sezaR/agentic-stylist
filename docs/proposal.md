# Agentic Stylist: a critic-guided agent for photo styling and editing

**Team:** Sezer Aptourachman (agent lead), M. Doğukan Dinçoğuz (vision tools), Ali Sarp (evaluation and demo)

## Problem

Giving a photo the look of a few reference images, or following an instruction such as "make the
umbrella blue", takes manual skill. A single model call picks settings blindly: it never sees its
own result. We build an agent that applies an edit, measures it, names what is wrong and tries
again, and we test whether that loop beats the single pass.

## System

```mermaid
flowchart LR
    I[Photo, references, instruction] --> P[Perceive: style profile]
    P --> L[Plan: VLM picks a tool and settings]
    L --> A[Act: colour tools, masked local edit]
    A --> C[Check: numeric critic and VLM judge]
    C -- accepted, stalled or out of budget --> O[Best result, full resolution]
    C -- critique and history --> L
```

The tools are interpretable (histogram and moment matching, exposure, contrast, white balance,
region-aware matching, masked instruction edits). The critic measures style distance, content
change and clipping. The loop stops on acceptance, on no progress for 2 rounds or at 4 rounds, and
always returns the best result seen. The planner is a VLM that runs locally.

Existing agentic retouching systems include JarvisArt and JarvisEvo. Our focus is an explicit,
measurable critic and stopping rule, and a study of which parts of the loop matter.

## Datasets

| Dataset | Used for |
|---------|----------|
| MIT-Adobe FiveK | few-shot imitation of one expert's retouching (dev 50, test 100-250 images) |
| MagicBrush | instruction edits (100-200 test samples) |
| Unsplash Lite | combined style and instruction requests, no ground truth |

## Baselines

- **B0:** no edit.
- **B1:** colour histogram matching to the pooled references.
- **B2:** one VLM call picks the tool settings, applied once, no critique.

## Metrics

- **FiveK:** PSNR, SSIM, ΔE00, LPIPS against the expert's retouch, for 1, 3, 5 and 10 references.
- **MagicBrush:** L1, L2, CLIP-I, DINO, CLIP-T, change outside the mask, VLM-judged success.
- **Unsplash:** style distance, an independent VLM judge, a pairwise human study (10+ people).
- **All:** seconds and model calls per image, 95% bootstrap intervals, Wilcoxon test against B2.

Ablations remove one idea at a time (critic, VLM judge, region tools, reference statistics, rounds).

## Timeline

| Week | Work | Gate |
|------|------|------|
| 1 | setup, splits, metrics, VLM choice | proposal approved |
| 2 | colour tools, baselines, experiment runner | B0-B2 scored on the dev set |
| 3 | planner, critic, stopping rule | loop runs end to end |
| 4 | region-aware and instruction edits, full resolution, demo UI | MVP frozen |
| 5 | experiments, ablations, error analysis | all numbers saved |
| 6 | report, demo, presentation | submission |
