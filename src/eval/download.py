"""Dataset downloads that give the same layout under data/ on every laptop."""

import http.client
import shutil
import urllib.request
import zipfile
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import pandas as pd

FIVEK_URL = "https://data.csail.mit.edu/graphics/fivek"
MAGICBRUSH_REPO = "osunlp/MagicBrush"
MAGICBRUSH_REVISION = "6c254560879df7851233ea0fd2ae2a62764d0ef2"
UNSPLASH_SIZE = "fm=jpg&q=95&w=2048&h=2048&fit=max"  # long edge at most 2048, never upscaled
TIMEOUT = 60  # seconds without data before a request fails

Files = list[tuple[str, str]]  # (url, path below the dataset folder)


def fivek_files(ids: Sequence[str]) -> Files:
    """DNG and expert C TIFF for every id, plus the two licence files."""
    files = [
        (f"{FIVEK_URL}/legal/{name}", name) for name in ("LicenseAdobe.txt", "LicenseAdobeMIT.txt")
    ]
    for image_id in ids:
        if Path(image_id).name != image_id:
            raise ValueError(f"not a file name: {image_id!r}")
        files.append((f"{FIVEK_URL}/img/dng/{quote(image_id)}.dng", f"dng/{image_id}.dng"))
        files.append(
            (f"{FIVEK_URL}/img/tiff16_c/{quote(image_id)}.tif", f"expert_c/{image_id}.tif")
        )
    return files


def unsplash_files(split: dict, photos: pd.DataFrame) -> Files:
    """The photos a splits/unsplash.json lists."""
    ids = split["references"] + [item["photo_id"] for item in split["requests"]]
    urls = photos.set_index("photo_id").photo_image_url
    if unknown := sorted(set(ids) - set(urls.index)):  # a different release of the Lite dataset
        raise ValueError(f"not in photos.tsv000: {', '.join(unknown)}")
    return [(f"{urls[i]}?{UNSPLASH_SIZE}", f"photos/{Path(i).name}.jpg") for i in ids]


def remote_size(url: str) -> int:
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        length = response.headers.get("Content-Length")
    if length is None:
        raise OSError(f"the server gave no Content-Length for {url}")
    return int(length)


def is_complete(path: Path, size: int) -> bool:
    """The skip rule: the file exists and has the expected number of bytes."""
    return path.is_file() and path.stat().st_size == size


def check(url: str, path: Path) -> str | None:
    """Say what is wrong with the local copy of url, or None. Downloads nothing."""
    size = remote_size(url)
    if not path.is_file():
        return f"missing {path}"
    if not is_complete(path, size):
        return f"bad size {path}: {path.stat().st_size} bytes, server has {size}"
    return None


def fetch(url: str, path: Path) -> None:
    """Download url to path, unless a file of the server's size is already there."""
    size = remote_size(url)
    if is_complete(path, size):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")  # so that path never holds half a file
    try:
        request = urllib.request.Request(url)
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response, part.open("wb") as out:
            shutil.copyfileobj(response, out)
        if part.stat().st_size != size:
            raise OSError(f"got {part.stat().st_size} of {size} bytes")
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)
    print(f"got {path.name}", flush=True)


def run_all(action: Callable[[str, Path], str | None], files: Files, root: Path) -> list[str]:
    """Run check or fetch on every file; return the problems instead of stopping at the first."""

    def one(item: tuple[str, str]) -> str | None:
        url, name = item
        try:
            return action(url, root / name)
        except (OSError, http.client.HTTPException) as error:  # HTTPError is an OSError
            return f"{name}: {error}"

    with ThreadPoolExecutor(max_workers=8) as pool:
        return [problem for problem in pool.map(one, files) if problem]


def download_magicbrush(folder: Path) -> None:
    """The dev and test parquet files, from the publisher's own repository."""
    from huggingface_hub import snapshot_download  # slow import, only needed here

    snapshot_download(
        MAGICBRUSH_REPO,
        repo_type="dataset",
        revision=MAGICBRUSH_REVISION,
        allow_patterns=["data/dev-*.parquet", "data/test-*.parquet"],
        local_dir=folder,
    )


def extract_unsplash(zip_path: Path, folder: Path) -> None:
    """Unpack the Lite zip; files that are already complete are left alone."""
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            if not is_complete(folder / member.filename, member.file_size):
                archive.extract(member, folder)  # zipfile keeps members inside folder
