import io
import zipfile

import pandas as pd
import pytest

from eval import download


class Response(io.BytesIO):
    def __init__(self, body: bytes, length: int):
        super().__init__(body)
        self.headers = {"Content-Length": str(length)}


@pytest.fixture
def server(monkeypatch):
    """A fake web server: {url: (body, advertised length)}. Records the GET requests."""
    files, gets = {}, []

    def urlopen(request, timeout):
        url = request.full_url
        body, length = files[url]
        if request.get_method() == "HEAD":
            return Response(b"", length)
        gets.append(url)
        return Response(body, length)

    monkeypatch.setattr(download.urllib.request, "urlopen", urlopen)
    return files, gets


def test_fivek_urls_are_encoded_but_local_names_are_not():
    files = {name: url for url, name in download.fivek_files(["a1-CRW 2 (1)"])}
    base = "https://data.csail.mit.edu/graphics/fivek"

    assert files["dng/a1-CRW 2 (1).dng"] == f"{base}/img/dng/a1-CRW%202%20%281%29.dng"
    assert files["expert_c/a1-CRW 2 (1).tif"] == f"{base}/img/tiff16_c/a1-CRW%202%20%281%29.tif"
    assert files["LicenseAdobe.txt"] == f"{base}/legal/LicenseAdobe.txt"
    assert files["LicenseAdobeMIT.txt"] == f"{base}/legal/LicenseAdobeMIT.txt"
    assert len(files) == 4


def test_fivek_rejects_an_id_that_is_a_path():
    with pytest.raises(ValueError):
        download.fivek_files(["../evil"])


def test_fetch_skips_a_file_of_the_servers_size(tmp_path, server):
    files, gets = server
    files["http://x/a"] = (b"new!", 4)
    (tmp_path / "a").write_bytes(b"old!")

    download.fetch("http://x/a", tmp_path / "a")

    assert gets == [] and (tmp_path / "a").read_bytes() == b"old!"


def test_fetch_downloads_a_missing_or_short_file(tmp_path, server):
    files, _ = server
    files["http://x/a"] = (b"whole", 5)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a").write_bytes(b"wh")

    download.fetch("http://x/a", tmp_path / "sub" / "a")

    assert (tmp_path / "sub" / "a").read_bytes() == b"whole"
    assert list((tmp_path / "sub").iterdir()) == [tmp_path / "sub" / "a"]


def test_fetch_never_keeps_a_truncated_download(tmp_path, server):
    files, _ = server
    files["http://x/a"] = (b"hal", 6)

    with pytest.raises(OSError):
        download.fetch("http://x/a", tmp_path / "a")

    assert list(tmp_path.iterdir()) == []


def test_verify_lists_missing_and_bad_files_without_downloading(tmp_path, server):
    files, gets = server
    listed = [(f"http://x/{n}", n) for n in ("good", "short", "gone")]
    for url, _ in listed:
        files[url] = (b"1234", 4)
    (tmp_path / "good").write_bytes(b"1234")
    (tmp_path / "short").write_bytes(b"12")

    problems = download.run_all(download.check, listed, tmp_path)

    assert len(problems) == 2
    assert "short" in problems[0] and "gone" in problems[1]
    assert gets == []


def test_run_all_reports_a_failed_file_and_carries_on(tmp_path, server):
    files, _ = server
    files["http://x/bad"] = (b"1", 2)
    files["http://x/ok"] = (b"12", 2)

    problems = download.run_all(
        download.fetch, [("http://x/bad", "bad"), ("http://x/ok", "ok")], tmp_path
    )

    assert len(problems) == 1 and problems[0].startswith("bad")
    assert (tmp_path / "ok").read_bytes() == b"12"


def test_unsplash_photo_urls_are_resized_and_named_by_id():
    photos = pd.DataFrame(
        {"photo_id": ["-a", "b"], "photo_image_url": ["https://img/1", "https://img/2"]}
    )
    split = {"references": ["-a"], "requests": [{"photo_id": "b"}]}

    files = download.unsplash_files(split, photos)

    assert files == [
        ("https://img/1?fm=jpg&q=95&w=2048&h=2048&fit=max", "photos/-a.jpg"),
        ("https://img/2?fm=jpg&q=95&w=2048&h=2048&fit=max", "photos/b.jpg"),
    ]


def test_unsplash_photo_missing_from_the_tables_is_named():
    photos = pd.DataFrame({"photo_id": ["a"], "photo_image_url": ["https://img/1"]})

    with pytest.raises(ValueError, match="gone"):
        download.unsplash_files({"references": ["gone"], "requests": []}, photos)


def test_extract_unsplash_keeps_files_that_are_already_complete(tmp_path):
    with zipfile.ZipFile(tmp_path / "lite.zip", "w") as archive:
        archive.writestr("same.tsv", "1234")
        archive.writestr("new.tsv", "5678")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "same.tsv").write_bytes(b"mine")

    download.extract_unsplash(tmp_path / "lite.zip", tmp_path / "out")

    assert (tmp_path / "out" / "same.tsv").read_bytes() == b"mine"
    assert (tmp_path / "out" / "new.tsv").read_bytes() == b"5678"
