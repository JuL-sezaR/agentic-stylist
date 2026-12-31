# docs (all)

- `proposal.md`, `decisions.md` (done)
- `data.md`: dataset licences, `data/` layout and the chosen FiveK sRGB rendering (done)
- `models.md`: every model used, its source, size and licence
- `thresholds.md` (week 2), `issues.md` and `failures-week3.md` (week 3)
- `future.md` (after the week 4 freeze), `error-analysis.md` (week 5)
- `report/`: the final report, ICLR 2027 style. Everything it needs is in this folder; figures are in
  `report/figures/`. Run `make_error_figs.py`, then `make_report_figs.py`, then `latexmk -lualatex main.tex`
  in the folder. The FiveK photo figures and the PDF are not committed
- `figs/`: figures
