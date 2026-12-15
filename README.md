# ELF: Evolution–Learning Flywheel for GPHH — Experiment Code

Code-only public repository for the manuscript *"ELF: An Evolution–Learning
Flywheel for Genetic Programming Hyper-Heuristics"* (under review).

## What is in this repository

Only source code and one pre-registered configuration file:

```
ELF_validation/
  elf_experiment.py        core ELF-Core / GP-B3 engine (single-file, no edits across experiments)
  bench_loader.py          CARP instance loader (expects ELF_validation/benchmarks/)
  pilot_bench.py           pilot-scale driver
  main_bench.py            benchmark-scale driver (E6 baselines)
  analyze.py               probe/benchmark analysis helpers
  e8_run.py / e8_analyze.py    E8 factorial (probe scale)
  e9_run.py / e9_analyze.py    E9 factorial (benchmark scale)
  e10_methods.py           E10 external-control arms (SAP, SAP+OW, KNN, MS)
  e10_run.py / e10_analyze.py          E10 probe scale (12,000 sims/run)
  e10_bench_run.py / e10_bench_analyze.py  E10 benchmark scale (24,000/12,000 sims/run)
  e10_knn_k.json           pre-registered KNN k selection (k=15; required by e10_bench_run.py)
ELF_paper/figs/
  elf_style.py             shared figure style
  make_figs.py             bakes the two data figures from deposited per-run JSON
  make_compare.py / make_decode.py / make_driftgrid.py / make_framework.py
                           schematic figure generators
```

## What is NOT in this repository

- **Per-run records and results** (`results_*.json(l)`, `*_stats.json`,
  `e10_manifest.json`): deposited with the manuscript and available from the
  corresponding author on reasonable request.
- **Benchmark instances**: the CARPLIB families used (gdb, bccm/val, eglese)
  are publicly available at <https://www.uv.es/~belengue/carp/>. Download them
  and place the `.dat` files under `ELF_validation/benchmarks/{gdb,bccm,eglese}/`
  before running any driver. SHA-256 hashes of the exact archives used are
  deposited with the manuscript.
- **Manuscript sources and compiled figures** (`.tex`, `.pdf`, `.drawio`):
  maintained separately.

## Requirements

- Python 3.11 (tested with numpy 2.4.6, scikit-learn 1.6.1, scipy)
- Figure scripts additionally need `matplotlib` and `scienceplots`

## Running

```bash
cd ELF_validation
# probe-scale E10 (writes results_e10_probe.jsonl, resumable; optional arm filter)
python3 e10_run.py main
# benchmark-scale E10, one family per invocation, optional arm (resumable)
python3 e10_bench_run.py main gdb e10_sap
# statistics (read the deposited or freshly produced records)
python3 e10_analyze.py
python3 e10_bench_analyze.py
```

`e10_run.py knn_pilot` re-runs the pre-registered KNN k selection and
overwrites `e10_knn_k.json`; the committed copy records the selected k=15.

Figure baking (`ELF_paper/figs/make_figs.py`) recomputes every plotted number
from the deposited per-run JSON; it expects `ELF_validation/` as a sibling of
`ELF_paper/` and the `results_*.json` files listed in its docstring.

Every run record embeds a SHA-256 fingerprint of the five runner/engine source
files, so results can be checked against the exact code version that produced
them.
