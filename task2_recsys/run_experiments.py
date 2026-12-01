"""Task 2 experiment driver: python -m task2_recsys.run_experiments <command>.

Commands: search-bpr, search-content, final, ablations, paired, hybrids, paired-hybrid, hybrid-logpop,
profile-sweep, app-alpha, shipped. Winners use val NDCG@10; the test set is only touched after selection.
"""

import json
import sys

import numpy as np
import torch

from shared.metrics import paired_bootstrap_ci, per_query_ndcg, ranks_of_targets
from shared.results import log_result
from task2_recsys.config import HR_KS, MODELS_DIR, SEED, TrainConfig, get_device, set_seed
from task2_recsys.data import load_content_features, load_task2
from task2_recsys.evaluate import _warm_mask_batch, evaluate_cold, evaluate_warm, summarize
from task2_recsys.hybrid import Blend, ItemKNN, UserAlphaBlend, _z
from task2_recsys.models import BPR, BPRContent, ContentOnly, ContentProfile, MaxSimContent, Popularity
from task2_recsys.train import train_bpr
from task2_recsys.tune import VAL_USERS, run_search, sample_configs

RESULTS = MODELS_DIR.parents[1] / "results"
CONTENT_PENALTIES = [1e-3, 1e-2, 1e-1]
SEEDS = (1, 2, 3)


def make_bpr(d):
    return lambda cfg: BPR(d.n_users, d.n_items, k=cfg.k)


def make_content(d, f, **kw):
    return lambda cfg: BPRContent(d.n_users, d.n_items, cfg.k, f.ing_idx, f.tag_idx,
                                  f.n_ing, f.n_tag, d.cold_idx, **kw)


def content_configs():
    """The same 12 base configs as BPR; each trial also draws one content penalty."""
    rng = np.random.default_rng(SEED)
    return [{**c, "reg_content": float(rng.choice(CONTENT_PENALTIES))} for c in sample_configs()]


def winner(path) -> dict:
    rows = json.load(open(path))
    best = max(rows, key=lambda r: r["val_ndcg10"])
    keys = ["k", "reg", "lr", "neg", "reg_content"]
    return {k: best[k] for k in keys if k in best}


def log_split(model, experiment, res, seed, user_mask=None):
    if user_mask is not None:
        res = {k: v[user_mask] for k, v in res.items()}
    for metric, (value, ci) in summarize(res).items():
        log_result("task2", experiment, model, metric, value, ci=ci, n=len(res["ranks"]), seed=seed)


def evaluate_and_log(model, name, d, seed):
    warm = evaluate_warm(model, d, "test")
    log_split(name, "warm", warm, seed)
    buckets = d.user_bucket[warm["users"]]
    for b in ("light", "medium", "heavy"):
        log_split(name, f"warm_{b}", warm, seed, user_mask=buckets == b)
    log_split(name, "cold", evaluate_cold(model, d), seed)


def search_bpr():
    d = load_task2()
    rows = run_search(make_bpr(d), d, sample_configs(), log=lambda s: print(s, flush=True))
    json.dump(rows, open(RESULTS / "task2_tuning_bpr.json", "w"), indent=1)
    print("DONE")


def search_content():
    d, f = load_task2(), load_content_features(load_task2().n_items)
    rows = run_search(make_content(d, f), d, content_configs(), log=lambda s: print(s, flush=True))
    json.dump(rows, open(RESULTS / "task2_tuning_bpr_content.json", "w"), indent=1)
    print("DONE")


def final():
    d = load_task2()
    f = load_content_features(d.n_items)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    pop = Popularity(d.item_pop)
    evaluate_and_log(pop, "popularity", d, None)
    setups = {"bpr": (make_bpr(d), winner(RESULTS / "task2_tuning_bpr.json")),
              "bpr_content": (make_content(d, f), winner(RESULTS / "task2_tuning_bpr_content.json"))}
    for name, (make, hp) in setups.items():
        print(name, "winner:", hp, flush=True)
        for seed in SEEDS:
            cfg = TrainConfig(**hp, val_users=VAL_USERS, seed=seed, max_epochs=100, patience=5)
            set_seed(seed)
            model = make(cfg).to(get_device())
            hist = train_bpr(model, d, cfg, verbose=False)
            torch.save(model.state_dict(), MODELS_DIR / f"{name}_seed{seed}.pt")
            json.dump(hist, open(RESULTS / f"task2_history_{name}_seed{seed}.json", "w"))
            evaluate_and_log(model, name, d, seed)
            print(f"  {name} seed {seed}: {len(hist)} epochs, saved + logged", flush=True)
    print("DONE")


def train_and_log(name, make, hp, d, seeds=SEEDS):
    for seed in seeds:
        cfg = TrainConfig(**hp, val_users=VAL_USERS, seed=seed, max_epochs=100, patience=5)
        set_seed(seed)
        model = make(cfg).to(get_device())
        hist = train_bpr(model, d, cfg, verbose=False)
        evaluate_and_log(model, name, d, seed)
        print(f"  {name} seed {seed}: {len(hist)} epochs, logged", flush=True)


def ablations():
    """Same hyperparameters as the full content model (the winner), one thing removed or changed."""
    d = load_task2()
    f = load_content_features(d.n_items)
    hp = winner(RESULTS / "task2_tuning_bpr_content.json")
    print("ablation config (the content winner, not re-tuned):", hp, flush=True)
    evaluate_and_log(ContentOnly(d.train_csr, f.ing_idx, f.tag_idx, f.n_ing, f.n_tag), "content_only", d, None)
    print("  content_only logged", flush=True)
    for name, kw in [("bpr_content_ing_only", {"use_tags": False}),
                     ("bpr_content_tags_only", {"use_ing": False}),
                     ("bpr_content_sqrtn", {"pool": "sqrt"})]:   # sum / sqrt(n); not a standard model name yet
        train_and_log(name, make_content(d, f, **kw), hp, d)
    print("DONE")


def paired():
    """Paired bootstrap on the same users: per-user values averaged over the 3 saved seeds."""
    d = load_task2()
    f = load_content_features(d.n_items)
    dev = get_device()

    def load(name, seed):
        m = (make_bpr(d) if name == "bpr" else make_content(d, f))(TrainConfig(k=16)).to(dev)
        m.load_state_dict(torch.load(MODELS_DIR / f"{name}_seed{seed}.pt", map_location=dev))
        return m.eval()

    def per_user(res):
        r = res["ranks"]
        return {"ndcg@10": per_query_ndcg(r, 10), "hr@10": (r <= 10).astype(float), "pairwise": res["pairwise"]}

    def over_seeds(name, ev):
        runs = [per_user(ev(load(name, s))) for s in SEEDS]
        return {k: np.mean([r[k] for r in runs], axis=0) for k in runs[0]}

    pop = Popularity(d.item_pop)
    rows = []
    for proto, ev in [("warm", lambda m: evaluate_warm(m, d, "test")), ("cold", lambda m: evaluate_cold(m, d))]:
        B, C, P = over_seeds("bpr", ev), over_seeds("bpr_content", ev), per_user(ev(pop))
        print(f"\n== {proto} test: difference and paired 95% CI")
        for k in B:
            for a, b, tag in [(C, B, "bpr_content - bpr"), (P, C, "popularity - bpr_content")]:
                lo, hi = paired_bootstrap_ci(a[k], b[k])
                diff = float(a[k].mean() - b[k].mean())
                rows.append({"protocol": proto, "metric": "pairwise_acc" if k == "pairwise" else k,
                             "comparison": tag, "difference": diff, "ci": [float(lo), float(hi)], "n": len(a[k])})
                print(f"  {k:<8} {tag:<26} {diff:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
    json.dump(rows, open(RESULTS / "task2_paired.json", "w"), indent=1)
    print("DONE")


ALPHAS = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)


def cold_halves(d):
    """Random 50/50 split of the cold queries (seed 258): half A for tuning, half B for reporting.
    Returns the generator too, so the caller's later draws are unchanged."""
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(d.cold_pos))
    return np.sort(perm[:len(perm) // 2]), np.sort(perm[len(perm) // 2:]), rng


def selected_alpha(family="hybrid_pop_content", path="task2_hybrid_curves.json") -> float:
    rows = [r for r in json.load(open(RESULTS / path)) if r["family"] == family]
    return max(rows, key=lambda r: r["rule"])["alpha"]


def hybrids():
    """ItemKNN plus two blends with content_only. Alpha maximizes warm-val NDCG@10 / popularity's +
    cold-half-A NDCG@10 / content_only's; cold results are reported on half B only."""
    d = load_task2()
    f = load_content_features(d.n_items)
    half_a, half_b, rng = cold_halves(d)
    val_users = np.sort(rng.choice(d.n_users, VAL_USERS, replace=False))

    pop = Popularity(d.item_pop)
    cont = ContentOnly(d.train_csr, f.ing_idx, f.tag_idx, f.n_ing, f.n_tag)
    knn = ItemKNN(d.train_csr)
    dev = get_device()

    def load(name, seed):
        m = (make_bpr(d) if name == "bpr" else make_content(d, f))(TrainConfig(k=16)).to(dev)
        m.load_state_dict(torch.load(MODELS_DIR / f"{name}_seed{seed}.pt", map_location=dev))
        return m.eval()

    def val_scores(model):
        w = evaluate_warm(model, d, "val", users=val_users)
        c = evaluate_cold(model, d, idx=half_a)
        return float(per_query_ndcg(w["ranks"], 10).mean()), float(per_query_ndcg(c["ranks"], 10).mean())

    ref_warm, _ = val_scores(pop)
    _, ref_cold = val_scores(cont)
    print(f"reference: popularity warm-val {ref_warm:.4f}, content_only cold-A {ref_cold:.4f}", flush=True)
    wk, ck = val_scores(knn)
    print(f"item_knn: warm-val {wk:.4f}, cold-A {ck:.4f}", flush=True)

    curves = {}
    families = {"hybrid_bpr_content": lambda s: load("bpr", s), "hybrid_pop_content": lambda s: pop}
    for fam, base_of in families.items():
        seeds = SEEDS if fam == "hybrid_bpr_content" else (None,)
        for a in ALPHAS:
            vals = [val_scores(Blend([(base_of(s), 1.0), (cont, a)])) for s in seeds]
            w, c = np.mean([v[0] for v in vals]), np.mean([v[1] for v in vals])
            curves[(fam, a)] = (w, c, w / ref_warm + c / ref_cold)
            print(f"  {fam:<20} alpha {a:<5} warm-val {w:.4f}  cold-A {c:.4f}  rule {curves[(fam, a)][2]:.3f}", flush=True)
    json.dump([{"family": k[0], "alpha": k[1], "warm_val_ndcg10": v[0], "cold_a_ndcg10": v[1], "rule": v[2]}
               for k, v in curves.items()], open(RESULTS / "task2_hybrid_curves.json", "w"), indent=1)
    best = {fam: max(ALPHAS, key=lambda a: curves[(fam, a)][2]) for fam in families}
    print("selected alpha:", best, flush=True)

    # Final: warm TEST (all users) and cold half B for every model; new models log warm too.
    def log_final(name, model, seed, warm=True):
        if warm:
            log_split(name, "warm", evaluate_warm(model, d, "test"), seed)
        log_split(name, "cold_b", evaluate_cold(model, d, idx=half_b), seed)

    log_final("popularity", pop, None, warm=False)
    log_final("content_only", cont, None, warm=False)
    log_final("item_knn", knn, None)
    for s in SEEDS:
        log_final("bpr", load("bpr", s), s, warm=False)
        log_final("bpr_content", load("bpr_content", s), s, warm=False)
        log_final("hybrid_bpr_content", Blend([(load("bpr", s), 1.0), (cont, best["hybrid_bpr_content"])]), s)
    log_final("hybrid_pop_content", Blend([(pop, 1.0), (cont, best["hybrid_pop_content"])]), None)
    print("DONE")


def personalization(model, d, users, top=10, n_popular=50):
    """How non-personal are a model's top-10 lists? (distinct share, share from the most popular recipes)."""
    popular = set(np.argsort(-d.item_pop)[:n_popular].tolist())
    lists = []
    for start in range(0, len(users), 256):
        u = users[start:start + 256]
        sc = model.score_all(torch.as_tensor(u, device=model.device)).float().cpu().numpy().copy()  # copy: Popularity returns one shared row
        sc[_warm_mask_batch(d, u, "val")] = -np.inf
        lists.extend(np.argsort(-sc, axis=1)[:, :top].tolist())
    flat = [i for l in lists for i in l]
    return {"distinct_share": len(set(flat)) / len(flat), "popular_share": float(np.mean([i in popular for i in flat]))}


def hybrid_logpop():
    """Same protocol and selection rule as `hybrids`, with log(1 + count) as the popularity part."""
    d = load_task2()
    f = load_content_features(d.n_items)
    half_a, half_b, rng = cold_halves(d)
    val_users = np.sort(rng.choice(d.n_users, VAL_USERS, replace=False))
    pop, lpop = Popularity(d.item_pop), Popularity(d.item_pop, log=True)
    cont = ContentOnly(d.train_csr, f.ing_idx, f.tag_idx, f.n_ing, f.n_tag)

    def val_scores(model):
        w = evaluate_warm(model, d, "val", users=val_users)
        c = evaluate_cold(model, d, idx=half_a)
        return float(per_query_ndcg(w["ranks"], 10).mean()), float(per_query_ndcg(c["ranks"], 10).mean())

    ref_warm, _ = val_scores(pop)
    _, ref_cold = val_scores(cont)
    print(f"reference: popularity warm-val {ref_warm:.4f}, content_only cold-A {ref_cold:.4f}", flush=True)
    rows = []
    for a in ALPHAS:
        w, c = val_scores(Blend([(lpop, 1.0), (cont, a)]))
        pers = personalization(Blend([(lpop, 1.0), (cont, a)]), d, val_users)
        rows.append({"family": "hybrid_logpop_content", "alpha": a, "warm_val_ndcg10": w, "cold_a_ndcg10": c,
                     "rule": w / ref_warm + c / ref_cold, **pers})
        print(f"  alpha {a:<5} warm-val {w:.4f}  cold-A {c:.4f}  rule {rows[-1]['rule']:.3f}  "
              f"distinct {pers['distinct_share']:.3f}  popular-share {pers['popular_share']:.3f}", flush=True)
    json.dump(rows, open(RESULTS / "task2_hybrid_logpop_curves.json", "w"), indent=1)
    best = selected_alpha("hybrid_logpop_content", "task2_hybrid_logpop_curves.json")
    print("selected alpha:", best, flush=True)
    model = Blend([(lpop, 1.0), (cont, best)])
    log_split("hybrid_logpop_content", "warm", evaluate_warm(model, d, "test"), None)
    log_split("hybrid_logpop_content", "cold_b", evaluate_cold(model, d, idx=half_b), None)

    print("\npersonalization on 500 validation users (top-10 lists):", flush=True)
    sample = val_users[:500]
    for name, m in [("popularity", pop), ("hybrid_pop_content (raw count, alpha 2)", Blend([(pop, 1.0), (cont, selected_alpha())])),
                    (f"hybrid_logpop_content (alpha {best})", model), ("content_only", cont)]:
        print(f"  {name:<42}", {k: round(v, 3) for k, v in personalization(m, d, sample).items()}, flush=True)
    print("DONE")


APP_ALPHA = 2.0
PROFILE_GRIDS = [("decay", [1.0, 0.99, 0.95, 0.9, 0.8]),      # recency weighting of the user's likes
                 ("gamma", [0.0, 0.25, 0.5]),                  # per-user alpha by history length
                 ("cap", [None, 50, 20, 10, 5]),               # use only the N most recent likes
                 ("nut_weight", [0.0, 0.1, 0.25, 0.5, 1.0])]   # nutrition + log(minutes) block


def profile_sweep():
    """Greedy sweep over the four app-side profile options.

    decay, cap and nut_weight are chosen by cold half-A NDCG@10; gamma by warm validation NDCG@10 (alpha
    cancels on cold). Ties go to the default. Half B is only used for the final report.
    """
    d = load_task2()
    f = load_content_features(d.n_items)
    half_a, half_b, rng = cold_halves(d)
    val_users = np.sort(rng.choice(d.n_users, VAL_USERS, replace=False))
    counts = np.asarray(d.train_csr.sum(axis=1)).ravel()
    lpop = Popularity(d.item_pop, log=True)

    def build(cfg):
        content = ContentProfile(d, f, decay=cfg["decay"], cap=cfg["cap"], nut_weight=cfg["nut_weight"])
        return UserAlphaBlend(lpop, content, APP_ALPHA, counts, gamma=cfg["gamma"])

    def score(cfg):
        m = build(cfg)
        warm = float(per_query_ndcg(evaluate_warm(m, d, "val", users=val_users)["ranks"], 10).mean())
        cold = float(per_query_ndcg(evaluate_cold(m, d, idx=half_a)["ranks"], 10).mean())
        pers = personalization(m, d, val_users[:500])
        return {"warm_val_ndcg10": warm, "cold_a_ndcg10": cold, **pers}

    cfg = {"decay": 1.0, "gamma": 0.0, "cap": None, "nut_weight": 0.0}
    rows = [{**cfg, "step": "baseline", **score(cfg)}]
    print("baseline", {k: round(v, 4) for k, v in rows[0].items() if isinstance(v, float)}, flush=True)
    for name, grid in PROFILE_GRIDS:
        key = "warm_val_ndcg10" if name == "gamma" else "cold_a_ndcg10"
        results = []
        for v in grid:
            r = {**cfg, name: v, "step": name, **score({**cfg, name: v})}
            results.append(r)
            rows.append(r)
            print(f"  {name}={str(v):<6} warm-val {r['warm_val_ndcg10']:.4f}  cold-A {r['cold_a_ndcg10']:.4f}"
                  f"  distinct {r['distinct_share']:.3f}  popular {r['popular_share']:.3f}", flush=True)
        best = max(results, key=lambda r: (round(r[key], 5), r[name] == grid[0]))
        cfg[name] = best[name]
        print(f"  -> {name} = {best[name]} (by {key})", flush=True)
    json.dump({"grids": dict(PROFILE_GRIDS), "rows": rows, "selected": cfg},
              open(RESULTS / "task2_profile_sweep.json", "w"), indent=1, default=str)
    print("\nselected profile:", cfg, flush=True)

    model = build(cfg)
    log_split("hybrid_profile", "warm", evaluate_warm(model, d, "test"), None)
    log_split("hybrid_profile", "cold_b", evaluate_cold(model, d, idx=half_b), None)
    base = build({"decay": 1.0, "gamma": 0.0, "cap": None, "nut_weight": 0.0})
    print("\nreport (half B / warm test):")
    for n, m in [("app model before the sweep", base), ("app model after the sweep", model)]:
        w = evaluate_warm(m, d, "test"); c = evaluate_cold(m, d, idx=half_b)
        p = personalization(m, d, val_users[:500])
        print(f"  {n:<28} warm hr@10 {(w['ranks'] <= 10).mean():.4f} ndcg {per_query_ndcg(w['ranks'], 10).mean():.4f}"
              f" | cold hr@10 {(c['ranks'] <= 10).mean():.4f} ndcg {per_query_ndcg(c['ranks'], 10).mean():.4f}"
              f" | distinct {p['distinct_share']:.3f} popular {p['popular_share']:.3f}", flush=True)
    print("DONE")


APP_ALPHAS = (0.1, 0.25, 0.5, 1.0, 2.0)


def select_app_alpha(n_val=1500):
    """Re-select the app's blend weight against the final content vector: maximize
    (warm-val NDCG@10 / popularity's) + (cold half-A NDCG@10 / content-only's). Content scores are reused across alphas."""
    from task2_recsys.artifacts import APP_EMB_WEIGHT, APP_NUT_WEIGHT, APP_TOP_M

    d = load_task2()
    f = load_content_features(d.n_items)
    half_a, half_b, rng = cold_halves(d)
    val_users = np.sort(rng.choice(d.n_users, VAL_USERS, replace=False))[:n_val]
    lpop = Popularity(d.item_pop, log=True)
    content = MaxSimContent(d, f, m=APP_TOP_M, nut_weight=APP_NUT_WEIGHT)
    content.X = ContentProfile(d, f, nut_weight=APP_NUT_WEIGHT, emb_weight=APP_EMB_WEIGHT).X

    def warm_ndcg(alphas, model_users):
        """NDCG@10 on the validation split for each alpha, in one pass over the users."""
        out = {a: [] for a in alphas}
        zpop = _z(lpop.score_all(torch.arange(1)))[0]
        for start in range(0, len(model_users), 256):
            u = model_users[start:start + 256]
            zc = _z(content.score_all(torch.as_tensor(u)))
            mask = _warm_mask_batch(d, u, "val")
            for a in alphas:
                sc = (zpop[None, :] + a * zc).numpy()
                r = ranks_of_targets(sc, d.val_item[u], exclude_mask=mask, rng=SEED)
                out[a].append(per_query_ndcg(r, 10))
        return {a: float(np.concatenate(v).mean()) for a, v in out.items()}

    ref_warm = warm_ndcg([0.0], val_users)[0.0]
    ref_cold = float(per_query_ndcg(evaluate_cold(content, d, idx=half_a)["ranks"], 10).mean())
    print(f"reference: popularity-only warm-val {ref_warm:.4f}, content-only cold-A {ref_cold:.4f}", flush=True)
    warm = warm_ndcg(list(APP_ALPHAS), val_users)
    rows = []
    for a in APP_ALPHAS:
        blend = Blend([(lpop, 1.0), (content, a)])
        cold = float(per_query_ndcg(evaluate_cold(blend, d, idx=half_a)["ranks"], 10).mean())
        pers = personalization(blend, d, val_users[:400])
        rows.append({"alpha": a, "warm_val_ndcg10": warm[a], "cold_a_ndcg10": cold,
                     "rule": warm[a] / ref_warm + cold / ref_cold, **pers})
        print(f"  alpha {a:<5} warm-val {warm[a]:.4f}  cold-A {cold:.4f}  rule {rows[-1]['rule']:.3f}"
              f"  distinct {pers['distinct_share']:.3f}  popular {pers['popular_share']:.3f}", flush=True)
    best = max(rows, key=lambda r: r["rule"])["alpha"]
    json.dump({"rows": rows, "selected_alpha": best}, open(RESULTS / "task2_app_alpha.json", "w"), indent=1)
    print(f"\nselected app alpha = {best} (by the rule)", flush=True)

    model = Blend([(lpop, 1.0), (content, best)])
    w = evaluate_warm(model, d, "test"); c = evaluate_cold(model, d, idx=half_b)
    log_split("hybrid_final", "warm", w, None)
    log_split("hybrid_final", "cold_b", c, None)
    print(f"final model, alpha {best}: warm TEST hr@10 {(w['ranks'] <= 10).mean():.4f} "
          f"ndcg@10 {per_query_ndcg(w['ranks'], 10).mean():.4f} pairwise {w['pairwise'].mean():.4f} | "
          f"cold half-B hr@10 {(c['ranks'] <= 10).mean():.4f} ndcg@10 {per_query_ndcg(c['ranks'], 10).mean():.4f}", flush=True)
    print("DONE")


def shipped():
    """The model the app serves (artifacts.APP_ALPHA with the final content vector), logged as
    `hybrid_final_app` on warm TEST (all users) and cold half B, plus its personalization on the same
    500 validation users that make_figures uses."""
    from task2_recsys.artifacts import APP_ALPHA, APP_EMB_WEIGHT, APP_NUT_WEIGHT, APP_TOP_M

    d = load_task2()
    f = load_content_features(d.n_items)
    _, half_b, rng = cold_halves(d)
    val_users = np.sort(rng.choice(d.n_users, VAL_USERS, replace=False))
    content = MaxSimContent(d, f, m=APP_TOP_M, nut_weight=APP_NUT_WEIGHT)
    content.X = ContentProfile(d, f, nut_weight=APP_NUT_WEIGHT, emb_weight=APP_EMB_WEIGHT).X
    model = Blend([(Popularity(d.item_pop, log=True), 1.0), (content, APP_ALPHA)])

    w = evaluate_warm(model, d, "test"); c = evaluate_cold(model, d, idx=half_b)
    log_split("hybrid_final_app", "warm", w, None)
    log_split("hybrid_final_app", "cold_b", c, None)
    pers = personalization(model, d, val_users[:500])
    out = {"alpha": APP_ALPHA, "top_m": APP_TOP_M, "nut_weight": APP_NUT_WEIGHT, "emb_weight": APP_EMB_WEIGHT,
           "warm_test": {m: {"value": v, "ci": ci} for m, (v, ci) in summarize(w).items()}, "warm_n": len(w["ranks"]),
           "cold_b": {m: {"value": v, "ci": ci} for m, (v, ci) in summarize(c).items()}, "cold_n": len(c["ranks"]),
           "personalization": pers, "personalization_users": 500}
    json.dump(out, open(RESULTS / "task2_shipped.json", "w"), indent=1, default=float)
    print(json.dumps({k: out[k] for k in ("warm_test", "cold_b", "personalization")}, default=float, indent=1))
    print("DONE")


def paired_hybrid():
    """Paired bootstrap of the popularity + content blend against the other models (same users)."""
    d = load_task2()
    f = load_content_features(d.n_items)
    dev = get_device()
    _, half_b, _ = cold_halves(d)
    pop = Popularity(d.item_pop)
    cont = ContentOnly(d.train_csr, f.ing_idx, f.tag_idx, f.n_ing, f.n_tag)
    hyb = Blend([(pop, 1.0), (cont, selected_alpha())])

    def load(name, seed):
        m = (make_bpr(d) if name == "bpr" else make_content(d, f))(TrainConfig(k=16)).to(dev)
        m.load_state_dict(torch.load(MODELS_DIR / f"{name}_seed{seed}.pt", map_location=dev))
        return m.eval()

    def per_user(res):
        r = res["ranks"]
        return {"ndcg@10": per_query_ndcg(r, 10), "hr@10": (r <= 10).astype(float), "pairwise": res["pairwise"]}

    def over_seeds(name, ev):
        runs = [per_user(ev(load(name, s))) for s in SEEDS]
        return {k: np.mean([r[k] for r in runs], axis=0) for k in runs[0]}

    print("alpha =", selected_alpha())
    for proto, ev, rivals in [("warm test", lambda m: evaluate_warm(m, d, "test"), ["popularity", "bpr", "bpr_content"]),
                              ("cold half B", lambda m: evaluate_cold(m, d, idx=half_b), ["bpr_content"])]:
        H = per_user(ev(hyb))
        for rival in rivals:
            R = per_user(ev(pop)) if rival == "popularity" else over_seeds(rival, ev)
            print(f"\n== {proto}: hybrid_pop_content - {rival}")
            for k in H:
                lo, hi = paired_bootstrap_ci(H[k], R[k])
                print(f"  {k:<8} {H[k].mean() - R[k].mean():+.4f}  [{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    {"search-bpr": search_bpr, "search-content": search_content, "final": final, "ablations": ablations, "paired": paired,
     "hybrids": hybrids, "paired-hybrid": paired_hybrid,
     "hybrid-logpop": hybrid_logpop, "profile-sweep": profile_sweep,
     "app-alpha": select_app_alpha, "shipped": shipped}[sys.argv[1]]()
