# src/eval (owner: C)

Everything that measures results.

- `metrics.py`: PSNR, SSIM, delta-E00, LPIPS on uint8 sRGB arrays (done)
- `download.py`, `splits.py`: dataset downloads and the dev/test/reference splits (done)
- `fivek.py`, `align.py`: DNG and expert TIFF to aligned sRGB pairs (done)
- critic diagnostics: style distance, content change, clipping (week 2)
- numeric critic and trace logger (week 3)
- instruction-edit metrics (week 4), statistics (week 5)
