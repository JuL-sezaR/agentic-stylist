# src/tools (owner: B)

Everything that reads or changes pixels. Each tool gets a test.

- `color.py`: `hist_match`, `moment_match`, `ot_transfer`, `param_edit`, each with a strength alpha
- `registry.py`: every tool's name, schema and function; `apply_call` runs one planned call
- `schemas.py`: the same tools as the planner sees them, with ranges (done)
- `profile.py`, `clip.py`: `build_style_profile(refs)`, the look in numbers (done)
- `segment.py`, `region.py`, `ground.py`, `edit.py`: semantic regions, region-aware matching, text grounding and masked local edits
- `fullres.py`: full-resolution transfer via 3D LUT (`method="lut"`), bilateral guided upsampling (`method="bilateral"`), and masked local paste
