"""Tests for shared/results.py and shared/plotting.py. Run from the repo root: pytest shared/tests"""

import json
import warnings

import matplotlib
matplotlib.use("Agg")      # no window needed

import numpy as np
import pytest

from shared import plotting
from shared.results import latest_results, load_results, log_result, results_table


@pytest.fixture
def path(tmp_path):
    return tmp_path / "results.jsonl"


def test_log_and_load_roundtrip(path):
    log_result("task2", "warm", "bpr", "ndcg@10", np.float32(0.3125), ci=(0.30, 0.32), n=100, seed=1,
               extra={"factors": np.int64(64)}, path=path)
    df = load_results(path)
    assert len(df) == 1
    row = df.iloc[0]
    assert (row.task, row.experiment, row.model, row.metric) == ("task2", "warm", "bpr", "ndcg@10")
    assert row.value == pytest.approx(0.3125)
    assert row.ci == [0.30, 0.32] and row.n == 100 and row.seed == 1 and row.extra == {"factors": 64}
    # one valid JSON object per line
    assert json.loads(path.read_text().strip())["metric"] == "ndcg@10"


def test_load_missing_file_is_empty(path):
    assert load_results(path).empty


def test_unknown_names_warn_but_log(path):
    with pytest.warns(UserWarning):
        log_result("task2", "warm", "bpr_typo", "ndcg@10", 0.1, path=path)
    assert len(load_results(path)) == 1


def test_standard_names_do_not_warn(path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        log_result("task2", "warm", "bpr", "hr@20", 0.1, path=path)          # any hr@k is fine
        log_result("task3", "swap_pred", "pmi", "precision@5", 0.1, path=path)
        log_result("task1", "masked_0.3", "jaccard", "recall@10", 0.1, path=path)


def test_bad_values_rejected(path):
    with pytest.raises(ValueError):
        log_result("task2", "warm", "bpr", "hr@10", float("nan"), path=path)
    with pytest.raises(ValueError):
        log_result("task2", "warm", "bpr", "hr@10", 0.5, ci=(0.6, 0.4), path=path)


def test_rerun_keeps_newest(path):
    log_result("task2", "warm", "bpr", "hr@10", 0.1, seed=1, path=path)
    log_result("task2", "warm", "bpr", "hr@10", 0.2, seed=1, path=path)      # re-run, same seed
    assert latest_results(path)["value"].tolist() == [0.2]


def test_results_table_averages_seeds_and_orders(path):
    for seed, v in [(1, 0.30), (2, 0.32), (3, 0.34)]:
        log_result("task2", "warm", "bpr_content", "hr@10", v, ci=(v - 0.01, v + 0.01), seed=seed, path=path)
    log_result("task2", "warm", "bpr", "hr@10", 0.25, ci=(0.24, 0.26), path=path)
    log_result("task2", "warm", "bpr", "ndcg@10", 0.15, path=path)
    log_result("task2", "cold", "bpr", "hr@10", 0.99, path=path)              # other experiment: ignored

    t = results_table("task2", "warm", ["hr@10", "ndcg@10"], models=["bpr", "bpr_content"], path=path)
    assert list(t.index) == ["bpr", "bpr_content"] and list(t.columns) == ["hr@10", "ndcg@10"]
    assert t.loc["bpr_content", "hr@10"] == pytest.approx(0.32)
    assert t.loc["bpr", "hr@10"] == pytest.approx(0.25)
    assert np.isnan(t.loc["bpr_content", "ndcg@10"])

    shown = results_table("task2", "warm", ["hr@10"], with_ci=True, path=path)
    assert shown.loc["bpr_content", "hr@10"] == "0.3200 [0.3100, 0.3300]"


def test_results_table_empty(path):
    assert results_table("task2", "warm", ["hr@10"], path=path).empty


def test_colors_fixed():
    assert plotting.color_for("bpr_content") == plotting.ACCENT
    assert plotting.color_for("bpr") != plotting.ACCENT
    assert plotting.color_for("some_new_model") == plotting.color_for("some_new_model")


def test_plots_draw(path):
    plotting.set_style()
    log_result("task2", "warm", "bpr", "hr@10", 0.25, ci=(0.24, 0.26), path=path)
    log_result("task2", "warm", "bpr_content", "hr@10", 0.30, ci=(0.29, 0.31), path=path)
    log_result("task2", "warm", "bpr_content", "ndcg@10", 0.18, path=path)
    ax = plotting.bar_with_ci("task2", "warm", ["hr@10", "ndcg@10"], models=["bpr", "bpr_content"], path=path)
    assert len(ax.patches) == 4 and ax.get_title() == "task2: warm"
    ax = plotting.line_chart([1, 5, 10], {"bpr": [0.1, 0.2, 0.25]}, bands={"bpr": ([0.09, 0.19, 0.24], [0.11, 0.21, 0.26])},
                             title="HR@k", xlabel="k", ylabel="hit rate")
    assert ax.get_xlabel() == "k"
    matplotlib.pyplot.close("all")


def test_groups_kept_apart(path):
    # one row per nutrient, same model/metric/seed: these are NOT re-runs of each other
    for nutrient, v in [("calories", 0.4), ("sugar_pdv", 0.2), ("sodium_pdv", 0.1)]:
        log_result("task3", "nutrition_reg", "ridge", "r2", v, extra={"nutrient": nutrient}, path=path)
    log_result("task3", "nutrition_reg", "ridge", "r2", 0.45, extra={"nutrient": "calories"}, path=path)  # re-run
    latest = latest_results(path)
    assert len(latest) == 3
    assert latest.set_index("nutrient").loc["calories", "value"] == pytest.approx(0.45)

    t = results_table("task3", "nutrition_reg", ["r2"], by="nutrient", path=path)
    assert t.loc[("ridge", "sugar_pdv"), "r2"] == pytest.approx(0.2)
    assert t.loc[("ridge", "calories"), "r2"] == pytest.approx(0.45)

    with pytest.warns(UserWarning):                 # averaging groups together is flagged
        results_table("task3", "nutrition_reg", ["r2"], path=path)

    one = results_table("task3", "nutrition_reg", ["r2"], where={"nutrient": "sodium_pdv"}, path=path)
    assert one.loc["ridge", "r2"] == pytest.approx(0.1)


def test_by_keeps_model_order(path):
    for m in ["ridge", "mean_nutrition"]:
        for n in ["sugar_pdv", "calories"]:
            log_result("task3", "nutrition_reg", m, "r2", 0.1, extra={"nutrient": n}, path=path)
    t = results_table("task3", "nutrition_reg", ["r2"], by="nutrient", models=["mean_nutrition", "ridge"], path=path)
    assert list(t.index) == [("mean_nutrition", "calories"), ("mean_nutrition", "sugar_pdv"),
                             ("ridge", "calories"), ("ridge", "sugar_pdv")]


def test_bar_where_filters_group(path):
    for prof, v in [("combined", 0.5), ("low_sugar", 0.9)]:
        log_result("task3", "health_gain", "ctx_mlp", "mean_gain", v, extra={"profile": prof}, path=path)
    ax = plotting.bar_with_ci("task3", "health_gain", ["mean_gain"], models=["ctx_mlp"],
                              where={"profile": "combined"}, path=path)
    assert ax.patches[0].get_height() == pytest.approx(0.5)
    matplotlib.pyplot.close("all")
