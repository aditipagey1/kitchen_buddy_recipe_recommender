"""
Results logger for Kitchen Buddy (owner: Aditya).

Every number that appears in the notebook or the video is logged ONCE with
`log_result`, and the summary tables read it back from results/results.jsonl.
That keeps the notebook, the slides and the video in agreement.

    from shared.results import log_result, results_table
    log_result("task2", "warm", "bpr", "ndcg@10", 0.312, ci=(0.301, 0.323), n=25000, seed=1)
    results_table("task2", "warm", ["hr@10", "ndcg@10"])

Use the standard task / experiment / model / metric names from
docs/complete_guide.md (section 6). An unknown name still gets logged, but a
warning is printed so typos are caught early.
"""

import json
import math
import warnings
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

# results/results.jsonl at the repo root, wherever this is imported from
RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "results.jsonl"

# Standard names from docs/complete_guide.md, section 6
STANDARD_NAMES = {
    "task1": {
        "experiment": {"masked_0.3", "masked_0.5", "masked_0.5_noise5", "substitute_variant"},
        "model": {"jaccard", "exact_blend", "soft_blend"},
        "metric": {"recall@1", "recall@5", "recall@10", "recall@50", "mrr"},
    },
    "task2": {
        "experiment": {"warm", "warm_light", "warm_medium", "warm_heavy", "cold", "rating"},
        "model": {"popularity", "bpr", "bpr_content", "bpr_content_ing_only", "bpr_content_tags_only",
                  "content_only", "global_mean", "shrunk_avg", "bias_only", "mf_bias", "gbm_stack"},
        "metric": {"hr@10", "ndcg@10", "pairwise_acc", "mse"},     # plus hr@k for any k
    },
    "task3": {
        "experiment": {"swap_pred", "nutrition_reg", "effect_validation", "health_gain", "textgen", "alignment",
                       "swap_pred_ablation"},
        "model": {"freq_swap", "pmi", "ctx_scorer", "mean_nutrition", "ridge", "gbm", "mlp",
                  "word_replace", "seq2seq", "ctx_logreg", "ctx_mlp", "matched",
                  "ctx_mlp_no_cats", "ctx_mlp_no_counts", "ctx_mlp_no_context", "ctx_mlp_gain_only",
                  "ctx_mlp_plaus_only", "empirical", "random", "regression"},
        "metric": {"hr@1", "hr@5", "hr@10", "mrr", "precision@k", "recall@k", "mse", "r2",
                   "sign_agreement", "corr", "mean_gain", "rouge", "bleu", "precision",
                   "r2_log", "mean_ctx_plausibility", "real_swap_rate", "share_positive"},
    },
}

COLUMNS = ["task", "experiment", "model", "metric", "value", "ci", "n", "seed", "extra", "logged_at"]


def _is_standard_metric(task, metric):
    allowed = STANDARD_NAMES[task]["metric"]
    if metric in allowed:
        return True
    # families with a variable k, e.g. hr@20, precision@5, recall@10
    prefix, _, k = metric.partition("@")
    return k.isdigit() and (f"{prefix}@k" in allowed or any(m.startswith(prefix + "@") for m in allowed))


def _check_names(task, experiment, model, metric):
    if task not in STANDARD_NAMES:
        warnings.warn(f"log_result: unknown task {task!r} (expected task1, task2 or task3)", stacklevel=3)
        return
    names = STANDARD_NAMES[task]
    if experiment not in names["experiment"]:
        warnings.warn(f"log_result: {experiment!r} is not a standard experiment name for {task}", stacklevel=3)
    if model not in names["model"]:
        warnings.warn(f"log_result: {model!r} is not a standard model name for {task}", stacklevel=3)
    if not _is_standard_metric(task, metric):
        warnings.warn(f"log_result: {metric!r} is not a standard metric name for {task}", stacklevel=3)


def _plain(x):
    """Turn numpy numbers (and nested lists/dicts of them) into plain Python for JSON."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if hasattr(x, "item"):          # numpy scalar
        return x.item()
    return x


def log_result(task: str, experiment: str, model: str, metric: str, value: float,
               ci: tuple[float, float] | None = None, n: int | None = None,
               seed: int | None = None, extra: dict | None = None, path=None) -> None:
    """Append one JSON line to results/results.jsonl.

    task, experiment, model, metric: standard names (see module docstring)
    value: the number itself
    ci:    (low, high) 95% bootstrap interval, if available
    n:     number of users / queries it was computed on
    seed:  training seed, if the model was trained (log each seed separately;
           results_table averages over seeds)
    extra: any other details worth keeping, e.g. {"k": 10, "factors": 64}
    path:  override the file location (tests only)
    """
    value = float(value)
    if math.isnan(value):
        raise ValueError(f"log_result: value is NaN for {task}/{experiment}/{model}/{metric}")
    if ci is not None:
        ci = [float(ci[0]), float(ci[1])]
        if not ci[0] <= ci[1]:
            raise ValueError(f"log_result: ci low {ci[0]} is above ci high {ci[1]}")
    _check_names(task, experiment, model, metric)
    row = {"task": task, "experiment": experiment, "model": model, "metric": metric, "value": value,
           "ci": ci, "n": None if n is None else int(n), "seed": None if seed is None else int(seed),
           "extra": _plain(extra), "logged_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    path = Path(path) if path else RESULTS_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def load_results(path=None) -> pd.DataFrame:
    """All logged results as a DataFrame, one row per log_result call (oldest first)."""
    path = Path(path) if path else RESULTS_PATH
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    rows = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                warnings.warn(f"load_results: skipping unreadable line {line_no} of {path}")
    return pd.DataFrame(rows, columns=COLUMNS)


def latest_results(path=None) -> pd.DataFrame:
    """Like load_results, but if the same (task, experiment, model, metric, seed) was
    logged more than once (e.g. after a re-run), keep only the newest entry."""
    df = load_results(path)
    if df.empty:
        return df
    key = ["task", "experiment", "model", "metric", "seed"]
    return df.assign(seed=df["seed"].astype("object")).drop_duplicates(subset=key, keep="last")


def results_table(task: str, experiment: str, metrics: list[str], with_ci: bool = False,
                  models: list[str] | None = None, path=None) -> pd.DataFrame:
    """Table with one row per model and one column per metric.

    Uses the newest entry for each seed and averages over seeds. The confidence
    interval shown is the average of the seeds' intervals.
    with_ci=True gives text cells like "0.312 [0.301, 0.323]" (for display);
    otherwise plain numbers (for further calculation or plotting).
    models: optional list fixing the row order (e.g. baseline first).
    """
    df = latest_results(path)
    df = df[(df["task"] == task) & (df["experiment"] == experiment) & (df["metric"].isin(metrics))]
    if df.empty:
        return pd.DataFrame(columns=metrics)
    df = df.assign(lo=df["ci"].map(lambda c: c[0] if c else float("nan")),
                   hi=df["ci"].map(lambda c: c[1] if c else float("nan")))
    agg = df.groupby(["model", "metric"]).agg(value=("value", "mean"), lo=("lo", "mean"), hi=("hi", "mean"))
    if with_ci:
        def fmt(r):
            if math.isnan(r["lo"]):
                return f"{r['value']:.4f}"
            return f"{r['value']:.4f} [{r['lo']:.4f}, {r['hi']:.4f}]"
        table = agg.apply(fmt, axis=1).unstack("metric")
    else:
        table = agg["value"].unstack("metric")
    table = table.reindex(columns=[m for m in metrics if m in table.columns])
    if models is not None:
        table = table.reindex([m for m in models if m in table.index])
    table.columns.name = None
    return table
