# Error analysis (dev set)

Finalized classification of the worst $10\%$ FiveK dev cases (`results/error_cases.csv`,
`team_label` verified visually against the rendered 512 px pairs and `agent_start_steer` outputs).
No frozen test ID is used here.

The system is `agent_start_steer`, $K = 5$, evaluated on the 50 FiveK dev IDs. The worst $10\%$ by
$\Delta E_{00}$ are 5 images; we include 3 additional diagnostic cases for 8 qualitative examples in
total.

## Classification rule

Each case is assigned the first primary cause that applies (and checked visually on `Input | Agent |
Expert C | References`):

1. **tool limit**: with the expert's own retouch given as the reference, `hist_match` and
   `moment_match` still miss by more than the dev median error of the agent (9.58);
2. **reference mismatch**: the expert's retouch is further from the references' look than the dev
   median (0.337 in the critic's style distance), and visual inspection confirms a scene-specific
   retouch absent from the references;
3. **critic misjudgement**: the critic scores the agent's result at least as high as the expert's.

**Segmentation error** cannot occur here: the style path uses no segmentation.

## Counts (worst 10%, 5 dev images)

| Class | Primary cause (`team_label`) | Secondary / also present |
|---|---:|---:|
| reference mismatch | 5 | 5 |
| critic misjudgement | 0 | 5 |
| tool limit | 0 | 0 |
| segmentation error | 0 | 0 |

The critic scores the expert's retouch above the agent's result on only **2 of all 50** dev images,
so *critic misjudgement* is systemic across the dev set rather than unique to the worst tail.

## The five worst cases

| id | $\Delta E_{00}$ agent | no edit | B1 | expert as ref | expert's gap to refs | critic: expert / result | `team_label` |
|---|---:|---:|---:|---:|---:|---|---|
| `a4478-_DSC9389` | 22.89 | 23.43 | 21.24 | 4.96 | 0.92 | -1.72 / -0.34 | reference mismatch |
| `a0236-060526_142240__MG_8129` | 21.95 | 19.46 | 27.78 | 4.21 | 0.74 | -1.32 / -0.39 | reference mismatch |
| `a1509-dvf_034` | 18.08 | 21.55 | 13.57 | 2.77 | 0.41 | -0.84 / -0.36 | reference mismatch |
| `a0644-IMG_1680` | 16.43 | 19.53 | 18.68 | 6.37 | 0.56 | -0.85 / -0.48 | reference mismatch |
| `a0061-jn_20080802_0003` | 15.53 | 16.66 | 18.73 | 5.29 | 0.35 | -0.98 / -0.12 | reference mismatch |

Visual inspection confirms that in all five cases Expert C made a strong scene-specific adjustment
that cannot be inferred from $K = 5$ unrelated reference photos:

- **`a4478`** (indoor portrait): Expert C turned it into a dramatic low-key portrait with a crushed
  black background; the agent kept the bright background and high midtones.
- **`a0236`** (man in a cap against the sky): Expert C brightened the portrait with clean neutral
  highlights. Following warmer, contrasty references, the agent darkened the face and added a warm
  pink-orange cast to the sky (worse than no edit: 21.95 vs. 19.46).
- **`a1509`** (city street in deep shadow): Expert C strongly lifted the street shadows so the
  pedestrians and pavement became clearly visible; the agent stayed close to the dark input.
- **`a0644`** (indoor portrait with a strong tungsten cast): Expert C neutralized the heavy yellow
  white-balance cast (wall turns clean white, background painting turns rich blue). Unrelated
  reference scenes cannot specify a photo-specific white-balance correction.
- **`a0061`** (church interior): Expert C darkened the wood and ambient light into a moodier look.
  The loop moved slightly in the right direction (start 16.10 $\to$ result 15.53), but stopped far
  short.

On `a0644`, `a0061`, and `a4478`, a residual 5–6 $\Delta E_{00}$ remains even when the expert's own
retouch is used as the reference, indicating a secondary local/tonal limit of global colour tools.

## Three additional qualitative cases (8 cases total)

| id | role | $\Delta E_{00}$: start $\to$ agent | visual finding |
|---|---|---|---|
| `a3570-IMG_6624` | loop helped most | 9.82 $\to$ 9.07 | One edit reduced warmth and saturation, cooling the yellow wall toward Expert C's cleaner balance. |
| `a4715-Duggan_090503_8760` | loop hurt most | 7.77 $\to$ 9.11 | **Critic misjudgement**: boosting warmth/saturation turned the sky golden-orange while Expert C kept it crisp cool blue; the critic's style gap fell (0.64 $\to$ 0.47) as true error worsened. |
| `a2324-IMG_1266` | best dev result | 4.49 $\to$ 4.49 | Expert C barely changed the misty coastal scene (no edit: 4.50); the agent's restraint kept the error low. |

Eight qualitative cases in total: six failures (the five worst plus the loop-hurt case `a4715`), one
modest improvement (`a3570`), and one best-case preservation (`a2324`).

## Generating the 8 report figures (FiveK pixels are never committed)

Per `docs/data.md`, MIT-Adobe FiveK pixels must not be committed to git. To generate all 8
side-by-side comparison strips (`Input | Agent | Expert C | Ref 1 | Ref 2`) plus the combined
8-row figure (`data/error_figs/all_8_cases.png`) for the report PDF:

```bash
uv run python scripts/make_error_figs.py
```

(Pass `--outputs <dir>` if your `agent_start_steer` PNGs live outside `results/agent_start_steer/outputs/`.)

## Takeaways

- Most error comes from scene-dependent retouching choices that unpaired reference photos do not
  contain. Better global tools alone will not close this gap; before/after reference pairs or an
  explicit user instruction would be needed.
- The critic's numeric score should not be interpreted as proximity to the expert retouch.
