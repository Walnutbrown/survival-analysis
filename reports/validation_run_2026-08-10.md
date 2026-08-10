# Local validation run — 2026-08-10

This log is intentionally local and uncommitted.

- `python -m unittest discover -s tests -v`: 2 tests passed.
- `python -m py_compile src/models/evaluate_out_of_time.py
  src/models/survival_utils.py`: passed.
- `git diff --check`: passed.
- A bounded smoke run (`--max-months 3 --max-train-rows 1000
  --num-boost-rounds 10`) completed and exercised the output files.
- The production-shaped first-five-vintage run (`--max-months 6
  --num-boost-rounds 100`) completed; its summary is in `MODEL_CARD.md`.
- A Kaplan–Meier baseline was scored on the same IBS support. The AFT model's
  mean IBS (`0.0286`) was slightly worse than the baseline (`0.0282`), so only
  the ranking signal should be discussed until calibration is improved.

The evaluator also contains explicit CLI caps for repeatable smoke tests. The
default remains full expanding-window training when those caps are omitted.
