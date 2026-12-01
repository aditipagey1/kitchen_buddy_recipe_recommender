"""
Shared plot style for Kitchen Buddy (owner: Aditya).

Use these helpers for every chart in the notebook so the same model always has
the same color: baselines in grays, the actual (advanced) models in the accent
color, intermediate models and ablations in muted colors.

    from shared import plotting
    plotting.set_style()
    plotting.bar_with_ci("task2", "warm", ["hr@10", "ndcg@10"], models=["popularity", "bpr", "bpr_content"])
"""

import math

import matplotlib.pyplot as plt
import numpy as np

ACCENT = "#2a6fdb"

# One color per model, fixed for the whole notebook
MODEL_COLORS = {
    # baselines and trivial floors: grays
    "popularity": "#b5b5b5", "global_mean": "#b5b5b5", "mean_nutrition": "#b5b5b5", "freq_swap": "#b5b5b5",
    "word_replace": "#b5b5b5",
    "jaccard": "#7f7f7f", "bpr": "#7f7f7f", "pmi": "#7f7f7f", "shrunk_avg": "#9a9a9a",
    "bias_only": "#8c8c8c", "ridge": "#7f7f7f",
    # intermediate models and ablations: muted colors
    "exact_blend": "#8fb3e8", "bpr_content_ing_only": "#8fb3e8", "bpr_content_tags_only": "#a8d5ba",
    "content_only": "#e6b88a", "mf_bias": "#8fb3e8", "mlp": "#8fb3e8",
    "ctx_logreg": "#8fb3e8", "item_knn": "#a8d5ba", "bpr_content_sqrtn": "#8fb3e8",
    "hybrid_pop_content": "#c9b3e0", "hybrid_logpop_content": "#c9b3e0", "hybrid_bpr_content": "#c9b3e0",
    "hybrid_profile": "#c9b3e0", "hybrid_final": "#7a5cc4", "hybrid_final_app": "#4b3191", "random": "#d9d9d9",
    "empirical": "#8fb3e8", "regression": ACCENT,
    # actual models: the accent color
    "soft_blend": ACCENT, "bpr_content": ACCENT, "ctx_scorer": ACCENT, "ctx_mlp": ACCENT, "gbm": ACCENT,
    "gbm_stack": ACCENT, "seq2seq": ACCENT,
}
_FALLBACK = ["#d95f5f", "#6bb36b", "#a07cc5", "#e0a030", "#4fb0b0"]


def color_for(model: str) -> str:
    """The fixed color for a model (unknown models get a stable fallback color)."""
    if model in MODEL_COLORS:
        return MODEL_COLORS[model]
    return _FALLBACK[sum(map(ord, model)) % len(_FALLBACK)]


def set_style():
    """Call once at the top of each notebook."""
    plt.rcParams.update({
        "figure.figsize": (7, 4),
        "figure.dpi": 110,
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.alpha": 0.3,
        "legend.frameon": False,
    })


def grouped_bars(values: dict, errors: dict | None = None, groups: list[str] | None = None,
                 title: str = "", ylabel: str = "", ax=None):
    """Grouped bar chart.

    values: {model: [one value per group]}, e.g. {"bpr": [0.31, 0.18], "bpr_content": [0.33, 0.20]}
    errors: optional {model: [(low, high) per group]} confidence intervals
    groups: labels under each group of bars (e.g. metric names or user buckets)
    """
    if ax is None:
        _, ax = plt.subplots()
    models = list(values)
    n_groups = len(next(iter(values.values())))
    groups = groups or [str(g) for g in range(n_groups)]
    width = 0.8 / len(models)
    x = np.arange(n_groups)
    for j, m in enumerate(models):
        v = np.asarray(values[m], dtype=float)
        yerr = None
        if errors and m in errors:
            lo = np.array([e[0] if e else np.nan for e in errors[m]], dtype=float)
            hi = np.array([e[1] if e else np.nan for e in errors[m]], dtype=float)
            yerr = np.nan_to_num(np.vstack([v - lo, hi - v]))
        ax.bar(x + (j - (len(models) - 1) / 2) * width, v, width, label=m, color=color_for(m),
               yerr=yerr, capsize=3, error_kw={"elinewidth": 1})
    ax.set_xticks(x, groups)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend()
    return ax


def bar_with_ci(task: str, experiment: str, metrics: list[str], models: list[str] | None = None,
                title: str | None = None, ylabel: str = "score", ax=None, where: dict | None = None, path=None):
    """Grouped bars straight from results.jsonl: one group per metric, one bar per model,
    error bars from the logged confidence intervals (averaged over seeds).
    where: keep one group of a per-group experiment, e.g. {"profile": "combined"}."""
    from shared.results import latest_results

    df = latest_results(path)
    df = df[(df["task"] == task) & (df["experiment"] == experiment) & (df["metric"].isin(metrics))]
    for k, v in (where or {}).items():
        df = df[df[k] == v]
    if df.empty:
        raise ValueError(f"bar_with_ci: no results logged for {task}/{experiment} with metrics {metrics}")
    models = models or sorted(df["model"].unique())
    values, errors = {}, {}
    for m in models:
        vals, errs = [], []
        for met in metrics:
            sub = df[(df["model"] == m) & (df["metric"] == met)]
            vals.append(sub["value"].mean() if len(sub) else float("nan"))
            cis = [c for c in sub["ci"] if c]
            errs.append((float(np.mean([c[0] for c in cis])), float(np.mean([c[1] for c in cis]))) if cis else None)
        values[m] = vals
        if any(e is not None for e in errs):
            errors[m] = errs
    return grouped_bars(values, errors or None, metrics, title or f"{task}: {experiment}", ylabel, ax)


def line_chart(x, series: dict, bands: dict | None = None, title: str = "", xlabel: str = "",
               ylabel: str = "", ax=None, log_x: bool = False):
    """Line chart, e.g. metric vs k or vs number of training interactions.

    series: {model: [y values]} sharing the same x
    bands:  optional {model: ([low values], [high values])} drawn as a shaded interval
    """
    if ax is None:
        _, ax = plt.subplots()
    for m, y in series.items():
        ax.plot(x, y, marker="o", label=m, color=color_for(m))
        if bands and m in bands:
            lo, hi = bands[m]
            ax.fill_between(x, lo, hi, color=color_for(m), alpha=0.15, linewidth=0)
    if log_x:
        ax.set_xscale("log")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    return ax
