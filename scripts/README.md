# scripts (all)

Commands you run by hand. Reusable logic belongs in `src/`.

- `bench_vlm.py`: compare VLM candidates (done)
- `check_gpu.py`: GPU name, free VRAM, one tensor operation (done)
- `download_data.py`: FiveK, MagicBrush, Unsplash, one layout under `data/` on every laptop (done)
- `prepare_fivek.py`: render FiveK to aligned sRGB; `check_fivek.py`: verify colour and alignment (done)
- `make_splits.py`: rewrite `splits/*.json` from their seed (done)
- `run_experiment.py --config configs/<name>.yaml` (week 2, C)
