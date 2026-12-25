"""Write docs/issues.md from the vocabulary in src/agent/issues.py.

    uv run python scripts/make_issues_doc.py
"""

from pathlib import Path

from agent.issues import markdown

PATH = Path(__file__).resolve().parents[1] / "docs" / "issues.md"

if __name__ == "__main__":
    PATH.write_text(markdown(), "utf-8", newline="\n")
    print(f"wrote {PATH}")
