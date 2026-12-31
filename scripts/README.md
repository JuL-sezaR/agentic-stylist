# scripts (all)

Commands you run by hand. Reusable logic belongs in `src/`.

- `bench_vlm.py`: compare VLM candidates (done)
- `check_gpu.py`: GPU name, free VRAM, one tensor operation (done)
- `download_data.py`: FiveK, MagicBrush, Unsplash, one layout under `data/` on every laptop (done)
- `prepare_fivek.py`: render FiveK to aligned sRGB; `check_fivek.py`: verify colour and alignment (done)
- `make_splits.py`: rewrite `splits/*.json` from their seed (done)
- `run_experiment.py --config configs/<name>.yaml`: run a system on a split (done)
- `run_diagnostics.py`: critic diagnostics on the dev set; `make_tool_figs.py`: `docs/figs/` (done)
- `check_score.py`: the current critic score against expert C on dev.
- `run_critic_check.py`, `calibrate_critic.py`: critic against expert C on dev; `check_judge.py`:
  the judge's gate; `show_trace.py`: a trace as text; `make_issues_doc.py`: `docs/issues.md` (done)
- `ab_presence_penalty.py`: the week 2 A/B of one VLM setting (done)
- `stylist.py`: the whole system on one photo (references, an instruction, or both); `app/viewer.py`
  shows the saved run (done)
- `try_local_edit.py`: local edits on MagicBrush dev; `check_instruction.py`: leakage and CLIP
  numbers; `check_fullres.py`: the full-resolution checks (done)
- `measure_cost.py`: seconds, VLM calls, tokens and GPU memory per system; `error_analysis.py`: the
  worst tenth of dev with a proposed class (done)
- `report_week5.py`: ablation table, K sweep table and plot; `run_magicbrush.py`: experiment 2
  (done)
- `run_exp3.py`, `judge_exp3.py`, `survey_exp3.py`: experiment 3, the independent judge and the human
  study (done)
- `make_report_figs.py`: the figures of `docs/report/`; `make_error_figs.py`: photos of the error cases, for its
  appendix (both keep dataset photos in `data/`, out of git)
