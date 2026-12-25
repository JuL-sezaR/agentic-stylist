# src/agent (owner: A)

The agent itself.

- `vlm.py`: the one way to call the VLM, with a disk cache (done)
- `b2.py`: the single-pass baseline, one VLM call applied once (done); tool schemas are in
  `src/tools/schemas.py`
- `planner.py`, `judge.py`: the two VLM questions of a round; `issues.py`: the judge's words and the
  knob for each (source of `docs/issues.md`)
- `loop.py`: plan, act, check, stop; returns the best eligible state (done)
- `grid.py`: the control without a VLM (done); the tool registry is `src/tools/registry.py`
- routing between style and instruction edits (week 4)
