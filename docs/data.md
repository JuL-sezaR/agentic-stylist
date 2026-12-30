# Data: licences, layout, rendering

`data/` is git-ignored. **Never commit dataset pixels.** Committed figures use skimage's sample
images (astronaut, coffee, chelsea).

## Licences

The texts are in `data/fivek/License*.txt` and `data/unsplash/TERMS.md` after downloading. This is
a summary for the team, not legal advice.

### MIT-Adobe FiveK

Two research licences: `LicenseAdobe.txt` (Adobe) and `LicenseAdobeMIT.txt` (Adobe and MIT). The
dataset page lists which photo is under which (`filesAdobe.txt`, `filesAdobeMIT.txt`).

- Use for your own **research** only; nothing aimed at commercial advantage or payment.
- Copies may be given to others only under the same conditions, with the copyright notice and
  licence attached. Teammates download from the source instead.
- Do not use the names of Adobe or MIT to endorse anything derived from the images.

Cite: Bychkovsky, Paris, Chan, Durand, *Learning Photographic Global Tonal Adjustment with a
Database of Input / Output Image Pairs*, CVPR 2011.

### MagicBrush

[CC BY 4.0](https://huggingface.co/datasets/osunlp/MagicBrush): anyone may get and share copies,
with attribution. Its source photos come from MS COCO; the COCO Consortium does not own them and
says their use must follow the Flickr Terms of Use.

Cite: Zhang, Mo, Chen, Sun, Su, *MagicBrush: A Manually Annotated Dataset for Instruction-Guided
Image Editing*, NeurIPS 2023.

### Unsplash Lite

Unsplash Dataset Terms (`TERMS.md`):

- We may download and store the photos in the Lite dataset and use them **internally** (§2.A).
  Fetching the listed photos for this research project is covered by that.
- We must **not publish, disclose or redistribute any part of the data** (§3.A, §3.B). So no
  Unsplash photo goes into the repo, the report, slides or a public demo, and none is sent to a
  hosted model. Ask Unsplash for written permission, or show a photo of our own instead.
- Delete disputed photos when Unsplash says so, and everything if the licence ends (§2.C, §13).

Each teammate downloads their own copy from <https://unsplash.com/data>.

## Layout

```
data/
  fivek/
    LicenseAdobe.txt  LicenseAdobeMIT.txt
    dng/<id>.dng            camera originals (download)
    expert_c/<id>.tif       expert C retouch, 16-bit ProPhoto RGB (download)
    srgb/input/<id>.png     rendered original, long edge 512 px (experiments)
    srgb/expert_c/<id>.png  expert retouch, same pixels, 512 px (see below)
    srgb/full/<id>.jpg      rendered original at full size (week 4)
    srgb/skipped.json       ids that could not be converted, with the reason
  magicbrush/data/          dev-*.parquet, test-*.parquet (4.6 GB)
  unsplash/                 *.tsv000 tables, TERMS.md
    photos/<id>.jpg         the 40 photos in splits/unsplash.json
  own/                      photos we picked ourselves, for the human study of experiment 3
    photos/  refs/          the photos to edit (about 20) and the references (5 are used)
    requests.csv            columns photo,instruction,question (see below)
    survey/                 made by scripts/survey_exp3.py: sheets, form texts, key.csv
```

**The `own` set** is shown to the people who answer the survey. The photos are not ours: they are stock
photos downloaded one by one, 22 from Unsplash and 5 references from Pexels, listed with their
original names in `results/exp3_own/sources.csv` (for photo 20 only part of the name was kept). They come
under the sites' normal licences (<https://unsplash.com/license>, <https://www.pexels.com/license/>), not
the Unsplash Lite dataset terms above; Unsplash+ photos were left out. The pictures are still not
committed. For a new set take stock photos like these or your own, without faces, number plates or
addresses. `instruction` is in English (the models read it), `question`
is the same wish in the language of the form. A line of `requests.csv`:
`lake.jpg,make the water a richer turquoise,suyu daha turkuaz yap`. The file names without their
endings end up in `results/`, so do not put a name or a place in them.

**What `srgb/expert_c` is used for.** For a reference-pool id it is the reference photo: the
expert's look that a system must copy. For a dev or test id it is the target: it is read only after
the system has answered, to score it.

FiveK for our 400 ids is about 24 GB downloaded and 2 GB converted.

## Commands

```powershell
uv run python scripts/download_data.py fivek            # re-run to resume, per file
uv run python scripts/download_data.py fivek --verify   # compare sizes, download nothing
uv run python scripts/download_data.py magicbrush       # pinned revision
uv run python scripts/download_data.py unsplash --zip <unsplash-research-dataset-lite-latest.zip>
uv run python scripts/prepare_fivek.py                  # DNG + TIFF -> srgb/
uv run python scripts/check_fivek.py                    # colour and alignment checks
uv run python scripts/make_splits.py                    # rewrites splits/*.json, same seed
```

The Lite zip is "latest" on Unsplash's side; if a newer release drops a listed photo, the download
stops and names it.

## The one sRGB rendering of FiveK

Every experiment uses these files. Changing anything here invalidates earlier numbers, and after
changing the rendering or the alignment you must delete `data/fivek/srgb` before running
`prepare_fivek.py` again: finished ids are skipped, so old and new renderings would mix.

**Input (DNG)**, rawpy 0.28.0 (LibRaw 0.22.2), 8-bit:

```python
raw.postprocess(use_camera_wb=True, output_color=rawpy.ColorSpace.sRGB,
                output_bps=8, gamma=(2.4, 12.92))   # the sRGB curve
```

Everything else is the rawpy default: AHD demosaic, orientation from the file, no noise reduction,
clipped highlights, and **automatic brightness on** (scales the image so that about 1% of pixels
clip). Without it many originals come out nearly black. The DNG's `BaselineExposure` is not applied.

**Target (expert C TIFF16)**: the embedded profile is ProPhoto RGB (gamma 1.8008, D50 white), read
from the file, not assumed. Linearise, apply the profile's matrix, adapt D50 to D65 (Bradford),
apply the sRGB matrix and curve, clip colours outside sRGB, round to 8-bit. Against LittleCMS
(`PIL.ImageCms`) on an 8-bit copy: mean difference 0.38 levels, 99th percentile 1.7 (10 pairs).

**Alignment** (`src/eval/align.py`): Lightroom crops the camera frame, LibRaw does not. SIFT
matches give the transform from expert to render. Normally it is a pure offset (the DNG's default
crop) and the render is cut with no resampling. Fuji S2 Pro files are the exception: Lightroom
writes them 1.41 times larger than LibRaw, so the render is warped to the expert's frame at its own
resolution. A pair is kept only if phase correlation then leaves at most 1 px at 1024 px long edge;
otherwise it is listed in `srgb/skipped.json`.

**Sizes**: 512 px long edge by area averaging, PNG; full-size input JPEG quality 95, no chroma
subsampling.
