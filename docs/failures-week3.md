# Week 3: every way the loop went wrong

Found by reading the traces of dev ids 1 to 10 (three runs, all inside the tuning half), then counted
on the final run of all 50. The examples in the fixed rows come from the earlier runs.
Read a trace with `uv run python scripts/show_trace.py traces/agent/<id>.json`.

Roles: **A** agent lead (planner, loop, judge), **B** vision tools, **C** evaluation and demo (critic).

## Fixed this week

| # | What went wrong | Fix | Who |
|---|-----------------|-----|-----|
| 1 | The judge answered `style_match` 1, natural 5, no issues for every agent result. Acceptance after a round was impossible. | It now writes its comparison before it scores, and the bar to accept is one the expert's own retouch passes. | A |
| 2 | After a rejected attempt the planner read the judge's words about it as a description of the photo it was editing, and reversed its move (`a4138`, `a0748`). | The critique says that the attempt is not in IMAGE 1, and that the measured numbers beat the judge. **Only partly fixed, see 9.** | A |
| 3 | The history said only that a score was lower, not why. | It now gives the style gap and the edit size before and after. | A |
| 4 | `moment_match` and `hist_match` turned rounding noise in flat or grey channels into strong colour (found by review; no dev photo triggers it). | A channel with almost no spread goes to the reference mean, also in `ot_transfer`. | B |
| 5 | `--limit` overwrote the 50-image results (found by review). | A limited run writes to `<name>-limit<N>`. | C |

## Open

| # | What goes wrong | Evidence | Next step | Who |
|---|-----------------|----------|-----------|-----|
| 6 | **The references do not say which way to edit.** The style term has the wrong sign against the expert. | Mean per-image Spearman -0.08 on its own; the week 2 distance -0.11 (`results/critic/correlation.csv`). | Team decision: fit the expert's change from reference pairs (breaks today's setting rule), or condition statistics on content (week 4 regions). | C, team |
| 7 | **An input inside the reference spread is "done"** although it is far from the expert. | `a0684`: style distance 0.03, accepted with no model call, dE00 13.5. | The spread of five different scenes is wide; more references (K sweep, week 5) or a narrower, content-aware target. | C |
| 8 | **The judge says little about style.** `style_match` is 2 for B1, for the expert and for untouched photos. It can also miss the edit: on `a0995` round 1 it calls an edited photo identical to the original. | `scripts/check_judge.py`; counts below. | Drop `style_match`, or show pairs (reference next to result) and ask which is closer. | A |
| 9 | **The planner moves against its own numbers, and follows the judge.** | Exposure moved away from the wanted median lightness in 7 of 23 first rounds and 8 of 18 later ones (`a0748` round 2). 19 of 156 checkable judge issues contradict the measurements. | Take the direction from the numbers in code and let the model choose only the knob and size; filter contradicting judge issues. | A |
| 10 | **The planner overshoots**: three to six sliders at once, whatever the size of the gap, so the edit penalty outweighs the gain. | `a4715` round 1: five sliders, style gap 0.80 to 0.82, score -0.80 to -1.08. | Ask for one or two sliders, or derive slider sizes from the gap and let the model only choose the direction. | A |
| 11 | **The planner almost never picks a matching tool**, only `param_edit`. | Counts below. | Offer the match tools explicitly for large gaps, or sweep their alpha numerically after the choice. | A, B |
| 12 | **A kept edit can be worse than none**: the critic likes it, the expert does not. | Not among the 3 returned edits of the final run, but `a0748` went from dE00 9.0 to 11.0 in an earlier one, and 4 of the grid control's 11 edits are worse than none. | Follows from 6; only a better target fixes it. | C |

## Counts on the 50 dev images

One agent run, `configs/exp1_agent.yaml`, 3.7 model calls and 13.9 s per image.

| What | Count |
|------|------:|
| Results that are the input unchanged | 47 of 50 |
| Returned edits, of which worse than the input | 3, of which 0 |
| Stops: stalled / accepted with no model call / planner proposed no change | 44 / 3 / 3 |
| Edits tried | 92 (+ 3 `no_change`), all `param_edit` |
| ... over a hard limit | 0 |
| ... kept | 4 |
| ... style statistics closer, but the edit cost more than the gain | 52 |
| ... style statistics further away (overshoot or wrong direction) | 36 |
| ... moving three or more sliders at once | 61 |
| Planner replies / judge replies with valid JSON | 95 of 95 / 92 of 92 |
| Judge verdicts that veto acceptance (`style_match` 1) | 3 of 92 |
| Issues the judge named most: `too_flat`, `undersaturated` | 56, 47 of 92 |

Two more open points follow from these counts:

| # | What goes wrong | Next step | Who |
|---|-----------------|-----------|-----|
| 13 | **The loop is nearly a no-op.** The edit penalty (0.5 per 10 Lab units) outweighs most gains, and 4 rounds end after 2 because nothing counts as progress. A looser penalty is not the answer: at 0.25 the grid's picks average dE00 10.98 on the 50, against 10.62 for no edit (`results/critic/calibration.csv`). | Needs a style signal worth trusting (6), then a new penalty. | C |
| 14 | **The judge calls buy almost nothing**: about half of the model calls, 3 verdicts of 92 that would veto, and the same two complaints for most photos. | Run one ablation without the judge in week 5; drop it if nothing changes. | A |
