# src/tools (owner: B)

Everything that reads or changes pixels. Each tool gets a test.

- `color.py`: `hist_match`, `moment_match`, `ot_transfer`, `param_edit`, each with a strength alpha
- `registry.py`: every tool's name, schema and function; `apply_call` runs one planned call
- `schemas.py`: the same tools as the planner sees them, with ranges (done)
- `profile.py`, `clip.py`: `build_style_profile(refs)`, the look in numbers (done)
- `segment`, `region_match`, `ground`, `local_edit`, full-resolution transfer (week 4)
