# Critic thresholds, first guess (week 2)

From the FiveK **dev** set only (50 images, K = 5). Numbers: `results/diagnostics/`, plots:
`notebooks/diagnostics.ipynb`, code: `src/eval/diagnostics.py`.

| Diagnostic | Passes if | How it was derived |
|------------|-----------|--------------------|
| `swd`, style distance in Lab | ≤ 9.8 ("matched": a stop signal only, never a reject) | median distance of one reference retouch to the other four (250 cases) |
| `lpips_input`, content change | ≤ 0.234 | 95th percentile of the expert targets against their inputs |
| `edge_ssim_input`, structure kept | ≥ 0.773 | 5th percentile of the expert targets |
| `new_clipped_pct`, new clipping | ≤ 24.8 | 95th percentile of the expert targets |
| `clip_cosine` | no threshold | does not separate the systems (see below); record it only |

## What the values look like (median; 5th to 95th percentile)

| Diagnostic | B0, no edit | B1, histogram match | Expert target |
|------------|------------:|--------------------:|--------------:|
| `swd` | 11.7 (6.2 to 18.2) | 3.2 (1.8 to 4.6) | 9.7 (5.2 to 18.9) |
| `clip_cosine` | 0.67 (0.57 to 0.77) | 0.70 (0.58 to 0.76) | 0.69 (0.58 to 0.80) |
| `lpips_input` | 0 | 0.326 (0.176 to 0.476) | 0.127 (0.054 to 0.234) |
| `edge_ssim_input` | 1 | 0.756 (0.506 to 0.904) | 0.918 (0.773 to 0.979) |
| `new_clipped_pct` | 0 | 15.8 (9.3 to 26.5) | 2.8 (0.0 to 24.8) |

Share of images that pass all three content and clipping limits: B0 100%, expert 82%, B1 20%.

## What this means for the week 3 critic

- **Do not minimise the style distance.** B1 gets to 3.2, far closer to the references than the
  expert's own retouch (9.7), and is the worst system against the expert. Below about 9.8 a photo is
  as close as another photo with the same look, so anything below it should count as equal. The
  value depends on the references, so the critic should compute this leave-one-out spread from its
  own K references; 9.8 is only its dev median.
- **The style distance is weak evidence.** Its median for no edit (11.7) is only a little above the
  expert's (9.7), and the two distributions overlap almost completely: it mostly measures scene
  content.
- **The clipping limit is loose.** The expert's new clipping has a long tail (75th percentile 5.4,
  95th 24.8), so the limit stops only 8% of B1. A per-image or tighter limit is worth testing.
- The limits were read off the dev set, the same set they are reported on. The LPIPS and edge SSIM
  limits use expert retouches, which the critic never sees for the image it is judging.

## Added in week 3

| Diagnostic | Passes if | How it was derived |
|------------|-----------|--------------------|
| `tone_order`, Spearman correlation of lightness, input against result | >= 0.98 | the lowest of 25 expert targets (dev ids 1 to 25) is 0.980, their 5th percentile 0.988; rejects painted or inverted regions that global tone tools cannot produce |

The critic (`src/eval/critic.py`) uses `lpips_input`, `edge_ssim_input`, `new_clipped_pct` and
`tone_order` as hard limits. `swd` is no longer part of its score (see `docs/decisions.md`).

### `swd` pass rates (measured by the week 2 review on the 50 dev images)

| Limit on `swd` | Expert target passes | B1 passes | B0 passes |
|----------------|---------------------:|----------:|----------:|
| one global limit, 9.8 | 50% | 100% | 36% |
| per image, from that image's own references | 50% | not measured | 34% |

A limit that fails half of the expert's own retouches cannot reject anything: it is a stop signal
only. The week 3 critic does not use `swd`; its own "matched" test also only stops the loop.
