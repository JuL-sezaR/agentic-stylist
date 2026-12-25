"""app/ is not a package, so the viewer is loaded from its path."""

import importlib.util
import sys
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "app" / "viewer.py"


def test_the_viewer_listens_on_this_machine_only(monkeypatch):
    spec = importlib.util.spec_from_file_location("viewer", PATH)
    viewer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(viewer)
    options = {}

    class Demo:
        def launch(self, **kwargs):
            options.update(kwargs)

    monkeypatch.setattr(viewer, "build", Demo)
    monkeypatch.setattr(sys, "argv", ["viewer.py"])

    viewer.main()

    assert options["server_name"] == "127.0.0.1" and options["share"] is False
