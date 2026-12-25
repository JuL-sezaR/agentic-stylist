# src/agent (owner: A)

The agent itself.

- `vlm.py`: the one way to call the VLM, with a disk cache (done)
- `b2.py`: the single-pass baseline, one VLM call applied once (done); tool schemas are in
  `src/tools/schemas.py`
- tool registry, planner loop, stopping rule, VLM judge (week 3)
- routing between style and instruction edits (week 4)
