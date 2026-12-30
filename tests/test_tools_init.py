import os
import runpy
import sys

import pytest

import tools

NAME = "HF_DEACTIVATE_ASYNC_LOAD"


@pytest.mark.parametrize(
    ("platform", "before", "after"),
    [("win32", {}, {NAME: "1"}), ("win32", {NAME: "0"}, {NAME: "0"}), ("linux", {}, {})],
)
def test_threaded_model_loading_is_off_on_windows_only(monkeypatch, platform, before, after):
    environ = dict(before)
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(os, "environ", environ)

    runpy.run_path(tools.__file__)

    assert environ == after
