import struct

import numpy as np
import pytest
import rawpy
import tifffile
from PIL import Image

from eval import fivek
from eval.align import resize

# ProPhoto primaries as an ICC profile stores them: columns are XYZ (D50) of red, green, blue.
PROPHOTO = np.array(
    [[0.7976749, 0.1351917, 0.0313534], [0.2880402, 0.7118741, 0.0000857], [0, 0, 0.8252100]]
)
# Lindbloom's published XYZ (D50) -> linear sRGB matrix, Bradford adapted: an independent check.
SRGB_FROM_D50 = np.array(
    [
        [3.1338561, -1.6168667, -0.4906146],
        [-0.9787684, 1.9161415, 0.0334540],
        [0.0719453, -0.2289914, 1.4052427],
    ]
)


def icc(tags: dict[str, bytes]) -> bytes:
    """The smallest thing read_profile needs: a header, a tag table and the tag data."""
    offset = 132 + 12 * len(tags)
    table, body = struct.pack(">I", len(tags)), b""
    for name, data in tags.items():
        table += struct.pack(">4sII", name.encode(), offset + len(body), len(data))
        body += data
    return bytes(128) + table + body


def matrix_profile(matrix: np.ndarray, gamma: float) -> bytes:
    tags = {}
    for column, channel in enumerate("rgb"):
        xyz = [round(v * 65536) for v in matrix[:, column]]
        tags[f"{channel}XYZ"] = b"XYZ " + bytes(4) + struct.pack(">3i", *xyz)
        tags[f"{channel}TRC"] = b"curv" + bytes(4) + struct.pack(">IH", 1, round(gamma * 256))
    return icc(tags)


def test_the_rendering_is_the_one_docs_data_md_states():
    assert fivek.RENDER == {
        "use_camera_wb": True,
        "output_color": rawpy.ColorSpace.sRGB,
        "output_bps": 8,
        "gamma": (2.4, 12.92),
    }


def test_read_profile_returns_the_matrix_and_gamma():
    matrix, gamma = fivek.read_profile(matrix_profile(PROPHOTO, 1.8))

    assert matrix == pytest.approx(PROPHOTO, abs=1e-4)
    assert gamma == pytest.approx(1.8, abs=1e-2)


def test_read_profile_refuses_other_kinds_of_profile():
    with pytest.raises(ValueError):
        fivek.read_profile(icc({"desc": b"text" + bytes(8)}))


def to_uint8(linear: np.ndarray) -> np.ndarray:
    linear = np.clip(linear, 0, 1)
    encoded = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
    return np.rint(255 * encoded)


def test_to_srgb_applies_curve_matrix_and_white_adaptation():
    encoded = np.array(
        [[[0, 0, 0], [65535, 65535, 65535], [25000, 25000, 25000], [42000, 30000, 18000]]],
        dtype=np.uint16,
    )

    result = fivek.to_srgb(encoded, PROPHOTO, 1.8)

    expected = to_uint8((encoded / 65535) ** 1.8 @ (SRGB_FROM_D50 @ PROPHOTO).T)
    assert result.dtype == np.uint8
    assert np.abs(result.astype(int) - expected.astype(int)).max() <= 1
    assert result[0, :2].tolist() == [[0, 0, 0], [255, 255, 255]]
    assert np.ptp(result[0, 2]) <= 1  # a grey stays grey: D50 white maps to D65 white


def write_pair(source):
    """Two TIFF-structured files laid out like the downloads: the DNG keeps its data in a SubIFD."""
    pixels = np.zeros((64, 64, 3), np.uint8)
    for folder in ("dng", "expert_c"):
        (source / folder).mkdir(parents=True)
    with tifffile.TiffWriter(source / "dng" / "a1.dng") as dng:
        dng.write(pixels[:8, :8], subifds=1)
        dng.write(pixels)
    tifffile.imwrite(source / "expert_c" / "a1.tif", pixels)


@pytest.mark.parametrize("name", ["dng/a1.dng", "expert_c/a1.tif"])
def test_convert_pair_refuses_a_half_downloaded_file(tmp_path, monkeypatch, name):
    photo = np.zeros((900, 1200, 3), np.uint8)
    monkeypatch.setattr(fivek, "render_dng", lambda path: photo)  # LibRaw would not complain
    monkeypatch.setattr(fivek, "read_expert", lambda path: photo)
    monkeypatch.setattr(fivek, "align", lambda render, expert: render)
    write_pair(tmp_path / "source")
    path = tmp_path / "source" / name
    path.write_bytes(path.read_bytes()[:-1000])

    with pytest.raises(ValueError, match="incomplete"):
        fivek.convert_pair("a1", tmp_path / "source", tmp_path)

    assert not fivek.is_done("a1", tmp_path)


def test_convert_pair_writes_the_three_images_and_is_then_done(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    photo = rng.integers(0, 256, (90, 120, 3), dtype=np.uint8).repeat(10, 0).repeat(10, 1)
    monkeypatch.setattr(fivek, "render_dng", lambda path: photo)
    # the fake expert is the negative of the render, so a mixed-up output cannot go unnoticed
    monkeypatch.setattr(fivek, "read_expert", lambda path: 255 - photo[10:810, 20:1044])
    monkeypatch.setattr(fivek, "align", lambda render, expert: render[10:810, 20:1044])
    write_pair(tmp_path / "source")

    assert not fivek.is_done("a1", tmp_path)
    fivek.convert_pair("a1", tmp_path / "source", tmp_path)

    assert fivek.is_done("a1", tmp_path)
    sizes = {
        name: Image.open(tmp_path / name).size
        for name in ("input/a1.png", "expert_c/a1.png", "full/a1.jpg")
    }
    assert sizes == {
        "input/a1.png": (512, 400),
        "expert_c/a1.png": (512, 400),
        "full/a1.jpg": (1024, 800),
    }
    assert not list(tmp_path.rglob("*.part.*"))
    crop = photo[10:810, 20:1044]
    written = {name: np.asarray(Image.open(tmp_path / name)) for name in sizes}
    assert np.array_equal(written["input/a1.png"], resize(crop, (512, 400)))
    assert np.array_equal(written["expert_c/a1.png"], resize(255 - crop, (512, 400)))
    assert np.abs(written["full/a1.jpg"].astype(int) - crop).mean() < 10


def test_skip_list_keeps_other_ids_and_drops_the_ones_that_now_work(tmp_path):
    path = tmp_path / "skipped.json"
    fivek.update_skipped(path, tried=["a", "b"], failures={"a": "bad", "b": "worse"})

    skipped = fivek.update_skipped(path, tried=["b", "c"], failures={"c": "new"})

    assert skipped == {"a": "bad", "c": "new"}
    assert fivek.update_skipped(path, tried=[], failures={}) == skipped
