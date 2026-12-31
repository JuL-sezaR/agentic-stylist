import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms


def _load_stylist():
    script = Path(__file__).resolve().parents[1] / "scripts" / "stylist.py"
    spec = importlib.util.spec_from_file_location("stylist", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_read_photo_applies_exif_orientation(tmp_path):
    stylist = _load_stylist()
    img = Image.new("RGB", (20, 10), color=(200, 50, 50))
    exif = Image.Exif()
    exif[274] = 6  # Rotate 90 CW -> 10 wide x 20 tall
    path = tmp_path / "rotated.jpg"
    img.save(path, exif=exif)

    arr = stylist.read_photo(path)

    assert arr.shape == (20, 10, 3) and arr.dtype == np.uint8


def test_read_photo_scales_16bit_greyscale_png_instead_of_clipping_to_white(tmp_path):
    stylist = _load_stylist()
    raw = np.full((8, 12), 32768, dtype=np.uint16)
    path = tmp_path / "grey16.png"
    Image.fromarray(raw).save(path)

    arr = stylist.read_photo(path)

    assert arr.shape == (8, 12, 3) and arr.dtype == np.uint8
    assert 126 <= int(arr[0, 0, 0]) <= 129
    assert arr[0, 0, 0] == arr[0, 0, 1] == arr[0, 0, 2]


def test_read_photo_handles_embedded_icc_profile(tmp_path):
    stylist = _load_stylist()
    srgb_bytes = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    img = Image.new("RGB", (10, 10), color=(120, 80, 40))
    path = tmp_path / "profiled.png"
    img.save(path, icc_profile=srgb_bytes)

    arr = stylist.read_photo(path)

    assert arr.shape == (10, 10, 3) and arr.dtype == np.uint8
    assert np.allclose(arr[0, 0], [120, 80, 40], atol=2)


def test_save_run_removes_stale_refs_and_zero_pads_names(tmp_path):
    stylist = _load_stylist()
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    folder = tmp_path / "run1"

    stylist.save_run(folder, img, [img, img, img], img, {"mode": "style"})
    assert sorted(p.name for p in folder.glob("ref*.png")) == ["ref01.png", "ref02.png", "ref03.png"]

    stylist.save_run(folder, img, [img], img, {"mode": "style"})
    assert sorted(p.name for p in folder.glob("ref*.png")) == ["ref01.png"]


def test_main_does_not_print_edit_defects_when_returned_round_is_zero(tmp_path, monkeypatch, capsys):
    stylist = _load_stylist()
    photo_path = tmp_path / "p.png"
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    Image.fromarray(img).save(photo_path)

    trace = {
        "mode": "instruction",
        "edit": {
            "stop_reason": "round_budget",
            "returned_round": 0,
            "note": "no attempt carried the instruction out: returned the photo unchanged",
            "rounds": [{"round": 1, "judge": {"valid": True, "defects": ["smear"]}}],
        },
    }
    monkeypatch.setattr(stylist, "ROOT", tmp_path)
    monkeypatch.setattr(stylist, "run_request", lambda *a, **kw: (img, trace))
    monkeypatch.setattr("sys.argv", ["stylist.py", "--photo", str(photo_path), "--instruction", "x"])

    stylist.main()
    out = capsys.readouterr().out
    assert "edit defects:" not in out
