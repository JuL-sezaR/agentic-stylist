"""Print run traces as readable text.

    uv run python scripts/show_trace.py traces/agent/*.json
"""

import argparse
import json
from pathlib import Path

from eval.trace import format_trace


def main() -> None:
    parser = argparse.ArgumentParser(description="Print JSON traces as text.")
    parser.add_argument("traces", type=Path, nargs="+")
    for path in parser.parse_args().traces:
        print(format_trace(json.loads(path.read_text("utf-8"))), end="\n\n")


if __name__ == "__main__":
    main()
