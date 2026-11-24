#!/usr/bin/env bash
# Rebuild every Task 3 output (about 12 minutes on a laptop GPU).
# Needs the shared data first: python -m data_pipeline.build_processed && python -m data_pipeline.make_splits
# Run from the repo root:  bash task3_swaps/run_all.sh
set -eo pipefail
# Drop old Task 3 rows from the shared results log; other tasks' rows stay.
python - <<'PY'
import json
from shared.results import RESULTS_PATH
if RESULTS_PATH.exists():
    rows = [l for l in RESULTS_PATH.read_text().splitlines() if l and json.loads(l)["task"] != "task3"]
    RESULTS_PATH.write_text("".join(r + "\n" for r in rows))
PY
python -m task3_swaps.pairs            # pair diffs, Word2Vec, alignment, label sample  (~1.5 min)
python -m task3_swaps.evaluate_swaps   # freq_swap, pmi, ctx_logreg, ctx_mlp           (~6 min)
python -m task3_swaps.nutrition        # nutrition regression, effects, validation      (~3 min)
python -m task3_swaps.gain             # health-gain evaluation                         (~0.5 min)
python task3_swaps/build_notebook.py   # regenerates notebooks/shoumik_task3.ipynb (overwrites edits!)
jupyter nbconvert --to notebook --execute --inplace notebooks/shoumik_task3.ipynb
jupyter nbconvert --to html notebooks/shoumik_task3.ipynb
