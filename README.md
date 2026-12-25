# agentic-stylist

An agent that gives a photo the look of reference images: a vision-language model plans an edit,
tools apply it, a critic scores it, and the loop repeats until the result is good enough.

**Status:** week 1 (setup). Plan and task owners: [Todo.md](Todo.md).

## Setup

Needs [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com/download) and an NVIDIA GPU
(PyTorch is the CUDA 13.0 build; uv downloads Python 3.14 itself).

```powershell
git clone https://github.com/JuL-sezaR/agentic-stylist.git
```
```powershell
cd agentic-stylist
```
```powershell
uv sync
```
```powershell
ollama pull qwen3.5:9b
```

Check that it works:

```powershell
uv run python -c "import agent, tools, eval"
```
```powershell
uv run pytest
```

## Asking the VLM

```python
from pydantic import BaseModel
from agent.vlm import ask

class Answer(BaseModel):
    warm: bool

ask(["photo.jpg"], "Is this photo warm-toned?", Answer)  # {'warm': ...}
```

Ollama must be running. Answers are cached in `.cache/vlm/`; delete that folder to ask again
(for example after re-pulling a model).

## Layout

Each folder has a README saying what goes in it.

| Path | Contents | Owner |
|------|----------|-------|
| `src/agent` | VLM access, planner, loop | A |
| `src/tools` | colour and edit tools | B |
| `src/eval` | metrics, critic numbers, traces | C |
| `app` | demo and trace viewer | C |
| `configs` | experiment configs and prompts | all |
| `scripts` | one-off commands (download, benchmark, experiments) | all |
| `splits` | dev, test and reference image IDs | C |
| `notebooks` | exploration and plots | all |
| `results` | metric tables and plots for the report | C |
| `traces` | per-run agent traces | all |
| `tests` | pytest tests | all |
| `docs` | proposal, decisions, data licences, figures | all |
| `data` | datasets, **never committed** (licences) | - |

Dependencies are pinned in `uv.lock`. Add one with `uv add <name>` and commit both
`pyproject.toml` and `uv.lock`.

## Results

None yet. The baseline table arrives in week 2.
