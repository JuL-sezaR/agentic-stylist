# src/tools (owner: B)

Everything that reads or changes pixels. Each tool gets a test.

- `color.py`: `hist_match`, `moment_match`, `param_edit`, each with a strength alpha (done)
- `schemas.py`: the same tools as the planner sees them, with ranges (done)
- `profile.py`, `clip.py`: `build_style_profile(refs)`, the look in numbers (done)
- `ot_transfer` (week 3)
- `segment`, `region_match`, `ground`, `local_edit`, full-resolution transfer (week 4)
