# Error analysis (draft, dev set)

**The classes below are proposals for the team to check, not the team's labels.** They come from the
numbers in `results/error_cases.csv` (`scripts/error_analysis.py`) and one person-free look at the
pictures by the assistant that wrote the script. Todo.md asks each member to label a third: fill
`team_label` in the CSV. No test id is involved.

The system is `agent_start_steer`, K = 5, the 50 dev ids. The worst 10% by dE00 are 5 images.

## Rule used for the proposal

The first that applies:

1. **tool limit**: with the expert's own retouch given as the reference, `hist_match` and
   `moment_match` still miss by more than the dev median error of the agent (9.58);
2. **reference mismatch**: the expert's retouch is further from the references' look than the dev
   median (0.337 in the critic's style distance);
3. **critic misjudgement**: the critic scores the agent's result at least as high as the expert's.

**Segmentation error** cannot occur here: the style path uses no segmentation.

## Counts

| Class | Proposed as first cause | Also true |
|---|---:|---:|
| reference mismatch | 5 | 5 |
| critic misjudgement | 0 | 5 |
| tool limit | 0 | 0 |
| segmentation error | 0 | 0 |

The critic scores the expert's retouch above the agent's result on only **2 of all 50** dev images,
so "critic misjudgement" is not special to the worst cases: the score prefers the agent's answer to
the right answer almost everywhere.

## The five worst

| id | dE00 agent | no edit | B1 | expert as reference | expert's gap to references | critic: expert / result | proposed |
|---|---:|---:|---:|---:|---:|---|---|
| a4478-_DSC9389 | 22.89 | 23.43 | 21.24 | 4.96 | 0.92 | -1.72 / -0.34 | reference mismatch |
| a0236-060526_142240__MG_8129 | 21.95 | 19.46 | 27.78 | 4.21 | 0.74 | -1.32 / -0.39 | reference mismatch |
| a1509-dvf_034 | 18.08 | 21.55 | 13.57 | 2.77 | 0.41 | -0.84 / -0.36 | reference mismatch |
| a0644-IMG_1680 | 16.43 | 19.53 | 18.68 | 6.37 | 0.56 | -0.85 / -0.48 | reference mismatch |
| a0061-jn_20080802_0003 | 15.53 | 16.66 | 18.73 | 5.29 | 0.35 | -0.98 / -0.12 | reference mismatch |

What the pictures show (the expert made a strong change that depends on the scene):

- **a4478** (indoor portrait): the expert made it much darker, a low-key portrait. The agent kept it
  bright.
- **a0236** (man with a cap against the sky): the expert made it much brighter. The references are
  saturated, contrasty scenes, and the agent went darker and warmer: worse than no edit.
- **a1509** (street in shadow): the expert lifted the shadows strongly. The photo's numbers are
  already close to the references', so nothing asked for a change.
- **a0644** (indoor portrait with a warm cast): the expert removed the cast. That is a white-balance
  correction of this photo, which reference photos of other scenes cannot express.
- **a0061** (church interior): the expert darkened it strongly. The loop moved a little the right
  way (start 16.10, result 15.53).

On a0644, a0061 and a4478 part of the gap (5 to 6 dE00) remains even with a perfect reference, so the
global tools would not have reproduced the retouch exactly either.

## Three more cases

| id | why it is here | dE00: start -> agent | what happened |
|---|---|---|---|
| a3570-IMG_6624 | the loop helped most | 9.82 -> 9.07 | one edit: less warmth and less colour, the right direction |
| a4715-Duggan_090503_8760 | the loop hurt most | 7.77 -> 9.11 | **critic misjudgement**: more saturation turned the sunset orange (expert: blue); the style gap fell 0.64 -> 0.47 while the truth got worse |
| a2324-IMG_1266 | best result | 4.49 -> 4.49 | the expert changed very little (no edit: 4.50), and the agent kept the start |

Eight cases in all, five of them failures plus the one the loop made worse.

## Pictures (not committed: FiveK pixels)

For an id, look at `data/fivek/srgb/input/<id>.png`, `results/agent_start_steer/outputs/<id>.png`
and `data/fivek/srgb/expert_c/<id>.png`; the references are listed under `references` in
`splits/fivek.json` (first five).

## What this suggests

- Most of the error is a choice the references do not contain. A better tool would not fix it; a
  different source of information (the references' before/after pairs, which the setting rule
  forbids, or an instruction from the user) might. This was not tested.
- The score should not be read as closeness to the expert.
