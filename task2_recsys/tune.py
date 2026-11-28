"""Random hyperparameter search shared by every trained Task 2 model.

Both waiters use the same `sample_configs` draws, so the trial budget is equal.
Each config trains with early stopping on a sampled validation set; the final
score used to compare configs is NDCG@10 on ALL validation users. The test set
is never touched here.
"""

import itertools
import json
import time
from dataclasses import asdict

import numpy as np

from task2_recsys.config import SEED, TrainConfig, get_device
from task2_recsys.evaluate import evaluate_warm, summarize
from task2_recsys.train import train_bpr

GRID = {"k": [16, 32, 64], "reg": [1e-5, 1e-4, 1e-3], "lr": [5e-4, 1e-3, 2e-3],
        "neg": ["uniform", "pop"]}
N_TRIALS = 12
VAL_USERS = 4000        # sampled validation used for early stopping inside a run (decision A)


def sample_configs(n=N_TRIALS, seed=SEED, grid=GRID) -> list[dict]:
    """n distinct grid points, the same ones for every model."""
    combos = [dict(zip(grid, vals)) for vals in itertools.product(*grid.values())]
    rng = np.random.default_rng(seed)
    return [combos[i] for i in rng.choice(len(combos), n, replace=False)]


def run_search(make_model, data, configs, extra_cfg=None, seed=1, log=print) -> list[dict]:
    """make_model(cfg: TrainConfig) -> model. Returns one row per config."""
    rows = []
    for n, hp in enumerate(configs, 1):
        cfg = TrainConfig(**hp, **(extra_cfg or {}), val_users=VAL_USERS, seed=seed,
                          max_epochs=100, patience=5)
        model = make_model(cfg).to(get_device())
        t0 = time.time()
        hist = train_bpr(model, data, cfg, verbose=False)
        best = max(hist, key=lambda r: r["val_ndcg@10"])
        full = summarize(evaluate_warm(model, data, "val"), ks=(10,), with_ci=False)
        row = {**hp, **(extra_cfg or {}), "epochs_run": len(hist), "best_epoch": best["epoch"],
               "val_ndcg10_sampled": best["val_ndcg@10"], "val_ndcg10": full["ndcg@10"][0],
               "val_hr10": full["hr@10"][0], "val_pairwise": full["pairwise_acc"][0],
               "seconds": round(time.time() - t0)}
        rows.append(row)
        log(f"[{n}/{len(configs)}] {json.dumps(row)}")
    return rows
