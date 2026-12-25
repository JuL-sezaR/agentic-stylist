# src/eval (owner: C)

Everything that measures results.

- `metrics.py`: PSNR, SSIM, delta-E00, LPIPS on uint8 sRGB arrays (done)
- `download.py`, `splits.py`: dataset downloads and the dev/test/reference splits (done)
- `fivek.py`, `align.py`: DNG and expert TIFF to aligned sRGB pairs (done)
- `runner.py`: config, split guard, metrics and traces (done)
- `diagnostics.py`: style distance, content change, new clipping (done)
- `critic.py`: hard limits, style distance and the one score; `trace.py`: a run's JSON as text (done)
- instruction-edit metrics (week 4), statistics (week 5)
