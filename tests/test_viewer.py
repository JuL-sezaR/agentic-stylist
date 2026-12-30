"""app/ is not a package, so the viewer is loaded from its path."""

import importlib.util
import sys
from pathlib import Path

import numpy as np

PATH = Path(__file__).resolve().parents[1] / "app" / "viewer.py"


def load_viewer():
    spec = importlib.util.spec_from_file_location("viewer", PATH)
    viewer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(viewer)
    return viewer


def test_the_viewer_listens_on_this_machine_only(monkeypatch):
    viewer = load_viewer()
    options = {}

    class Demo:
        def launch(self, **kwargs):
            options.update(kwargs)

    monkeypatch.setattr(viewer, "build", Demo)
    monkeypatch.setattr(sys, "argv", ["viewer.py"])

    viewer.main()

    assert options["server_name"] == "127.0.0.1" and options["share"] is False


def test_selecting_a_run_does_not_read_the_list_of_runs_again(monkeypatch):
    viewer = load_viewer()
    listed = []
    picture = np.zeros((4, 6, 3), np.uint8)
    trace = {"rounds": [], "stop_reason": "accepted", "note": "x"}
    run = {"input": picture, "result": picture, "refs": [picture], "trace": trace}
    runs = {"runs/a": Path("a")}
    monkeypatch.setattr(viewer, "list_runs", lambda root: listed.append(root) or runs)
    monkeypatch.setattr(viewer, "load_run", lambda path, root: run)

    demo = viewer.build()
    for event in demo.fns.values():  # the selection and the page load
        inputs, _, _, text = event.fn("runs/a")
        assert len(inputs) == 2 and "accepted" in text

    assert len(demo.fns) == 2 and len(listed) == 1
