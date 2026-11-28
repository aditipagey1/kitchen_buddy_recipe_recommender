"""Toy-data tests for Task 2 (no real data needed). Run from the repo root: pytest task2_recsys/tests"""

import numpy as np
import torch

from task2_recsys.config import TrainConfig
from task2_recsys.data import build
from task2_recsys.evaluate import evaluate_cold, evaluate_warm, summarize
from task2_recsys.models import BPR, Popularity
from task2_recsys.train import NegativeSampler, train_bpr


def toy(n_users=60, n_warm=40, n_cold=10, seed=0):
    """Users in 3 taste groups; each likes most items of their group's slice."""
    rng = np.random.default_rng(seed)
    n_items = n_warm + n_cold
    group = np.arange(n_users) % 3
    slice_ = np.array_split(np.arange(n_warm), 3)
    tu, ti, val, test = [], [], np.zeros(n_users, int), np.zeros(n_users, int)
    for u in range(n_users):
        liked = rng.permutation(slice_[group[u]])
        val[u], test[u] = liked[0], liked[1]
        for i in liked[2:]:
            tu.append(u); ti.append(i)
    cold = np.arange(n_warm, n_items)
    cu = np.arange(n_users)
    cpos = rng.choice(cold, n_users)
    cneg = np.stack([rng.choice(np.setdiff1d(cold, [p]), 9, replace=False) for p in cpos])
    return build(n_users, n_items, cold, tu, ti, val, test, cu, cpos, cneg)


def test_negative_sampler_never_returns_positive_or_cold():
    d = toy()
    for mode in ("uniform", "pop"):
        s = NegativeSampler(d, mode, 1)
        u = d.train_u
        j = s.sample(u)
        assert d.warm_mask[j].all()
        assert not d.train_csr[u, j].A1.astype(bool).any()


def test_bpr_learns_and_beats_popularity():
    d = toy()
    model = BPR(d.n_users, d.n_items, k=8)
    cfg = TrainConfig(k=8, lr=0.02, batch_size=64, max_epochs=30, patience=30, val_users=None, reg=1e-5)
    hist = train_bpr(model, d, cfg, verbose=False)
    assert hist[-1]["loss"] < hist[0]["loss"]
    bpr = summarize(evaluate_warm(model, d, "val"), with_ci=False)["ndcg@10"][0]
    pop = summarize(evaluate_warm(Popularity(d.item_pop), d, "val"), with_ci=False)["ndcg@10"][0]
    assert bpr > pop


def test_warm_ranking_masks_train_items_and_cold_items():
    d = toy()

    class Oracle:                       # scores the held-out item highest, then the train items
        device = torch.device("cpu")
        def score_all(self, users):
            s = torch.zeros(len(users), d.n_items)
            s[:, d.cold_idx] = 100.0    # cold items would win if not masked
            for r, u in enumerate(users.tolist()):
                s[r, d.train_csr[u].indices] = 50.0
                s[r, d.val_item[u]] = 10.0
            return s

    res = evaluate_warm(Oracle(), d, "val")
    assert (res["ranks"] == 1).all()    # train + cold are masked, held-out wins


def test_test_split_masks_validation_item():
    d = toy()

    class ValLover:
        device = torch.device("cpu")
        def score_all(self, users):
            s = torch.zeros(len(users), d.n_items)
            for r, u in enumerate(users.tolist()):
                s[r, d.val_item[u]] = 5.0
            return s

    res = evaluate_warm(ValLover(), d, "test")
    assert res["ranks"].mean() > 5      # val item masked, so it cannot push the test item down


def test_cold_evaluation_chance_level_for_popularity():
    d = toy()
    res = evaluate_cold(Popularity(d.item_pop), d)
    assert 3 < res["ranks"].mean() < 8  # ties broken randomly among 10 candidates: mean about 5.5


# ---- content model -------------------------------------------------------------------

from task2_recsys.data import pad_lists
from task2_recsys.models import BPRContent


def toy_features(d, n_ing=12, n_tag=6, seed=0):
    """Items in the same taste group share ingredients; cold items are group-labelled too."""
    rng = np.random.default_rng(seed)
    n_warm = int(d.warm_mask.sum())
    group = {i: (3 * i // n_warm if i < n_warm else int(rng.integers(0, 3))) for i in range(d.n_items)}
    ing = {i: [group[i] * 3 + j for j in rng.permutation(3)[:2]] + [int(rng.integers(9, 12))] for i in group}
    tag = {i: [group[i] * 2, group[i] * 2 + 1] for i in group}
    ing[0] = []                                   # an item with an empty ingredient list
    return pad_lists(ing, d.n_items, n_ing), pad_lists(tag, d.n_items, n_tag), n_ing, n_tag, group


def make_content(d, k=8, **kw):
    ing, tag, n_ing, n_tag, _ = toy_features(d)
    return BPRContent(d.n_users, d.n_items, k, ing, tag, n_ing, n_tag, d.cold_idx, **kw)


def test_content_model_equals_bpr_when_content_weights_are_zero():
    d = toy()
    base = BPR(d.n_users, d.n_items, k=8)
    m = make_content(d, k=8)
    m.user.weight.data.copy_(base.user.weight)
    m.item.weight.data.copy_(base.item.weight)
    m.item_bias.weight.data.copy_(torch.randn_like(base.item_bias.weight))
    base.item_bias.weight.data.copy_(m.item_bias.weight)
    m.proj.weight.data.zero_()
    m.content_bias.weight.data.zero_()
    users = torch.arange(d.n_users)
    warm = torch.as_tensor(np.flatnonzero(d.warm_mask))
    assert torch.allclose(m.score_all(users)[:, warm], base.score_all(users)[:, warm], atol=1e-6)


def test_empty_ingredient_list_gives_finite_scores():
    d = toy()
    m = make_content(d)
    s = m.score_all(torch.arange(5))
    assert torch.isfinite(s).all()
    assert torch.equal(m.pooled(torch.tensor([0]))[0, :8], torch.zeros(8))   # item 0: no ingredients


def test_cold_items_ignore_their_untrained_free_embedding():
    d = toy()
    m = make_content(d)
    users = torch.arange(10)
    before = m.score_all(users)[:, d.cold_idx].clone()
    m.item.weight.data[torch.as_tensor(d.cold_idx)] += 5.0
    m.item_bias.weight.data[torch.as_tensor(d.cold_idx)] += 5.0
    assert torch.allclose(m.score_all(users)[:, d.cold_idx], before)


def test_content_helps_on_cold_items_where_plain_bpr_is_at_chance():
    """Each user's true cold item is from their own taste group; the rivals are from other groups."""
    import dataclasses
    d = toy(n_users=90, n_warm=60, n_cold=60)   # many cold items: with 10, chance-level ranks are too noisy
    group = toy_features(d)[4]
    by_group = {g: np.array([i for i in d.cold_idx if group[i] == g]) for g in range(3)}
    assert all(len(v) for v in by_group.values())
    rng = np.random.default_rng(1)
    pos = np.array([rng.choice(by_group[u % 3]) for u in range(d.n_users)])
    negs = np.stack([rng.choice(np.concatenate([by_group[g] for g in range(3) if g != u % 3]), 9)
                     for u in range(d.n_users)])
    d = dataclasses.replace(d, cold_users=np.arange(d.n_users), cold_pos=pos, cold_negs=negs)

    cfg = TrainConfig(k=8, lr=0.02, batch_size=64, max_epochs=40, patience=40, val_users=None,
                      reg=1e-5, reg_content=1e-4)
    content = make_content(d)
    train_bpr(content, d, cfg, verbose=False)
    plain = BPR(d.n_users, d.n_items, k=8)
    train_bpr(plain, d, cfg, verbose=False)
    r_content = evaluate_cold(content, d)["ranks"].mean()
    r_plain = evaluate_cold(plain, d)["ranks"].mean()
    assert 4.3 < r_plain < 6.7         # plain BPR is at chance (5.5 of 10)
    assert r_content < 2               # content ranks the right-group item near the top


def test_ablation_flags_zero_the_other_feature_family():
    d = toy()
    m = make_content(d, use_tags=False)
    assert torch.equal(m.pooled(torch.arange(5))[:, 8:], torch.zeros(5, 8))


def test_rating_weight_one_changes_nothing_and_weights_run():
    import dataclasses
    from task2_recsys.config import set_seed
    d = toy()
    d_rated = dataclasses.replace(d, train_rating=np.where(np.arange(len(d.train_u)) % 2 == 0, 5, 4).astype(float))
    cfg = TrainConfig(k=8, lr=0.02, batch_size=64, max_epochs=3, patience=3, val_users=None, reg=1e-5)

    def run(data, c):
        set_seed(0)                                   # same initial dots for every run
        return [r["loss"] for r in train_bpr(BPR(data.n_users, data.n_items, k=8), data, c, verbose=False)]

    assert run(d, cfg) == run(d_rated, cfg)           # weight 1: identical to no ratings at all
    h3 = run(d_rated, dataclasses.replace(cfg, rating_weight=3.0))
    assert np.isfinite(h3).all() and h3[0] != run(d_rated, cfg)[0]


def test_sqrt_pooling_equals_mean_times_sqrt_n_and_handles_empty_lists():
    d = toy()
    m_mean, m_sqrt = make_content(d), make_content(d, pool="sqrt")
    m_sqrt.load_state_dict(m_mean.state_dict())
    items = torch.arange(1, 6)
    n = (m_mean.ing_idx[items] != m_mean.n_ing).sum(-1, keepdim=True).float()
    assert torch.allclose(m_sqrt.pooled(items)[:, :8], m_mean.pooled(items)[:, :8] * n.sqrt(), atol=1e-6)
    assert torch.equal(m_sqrt.pooled(torch.tensor([0]))[0, :8], torch.zeros(8))   # item 0 is empty


def test_content_only_ranks_same_group_items_first_on_cold_queries():
    from task2_recsys.models import ContentOnly
    d = toy(n_users=90, n_warm=60, n_cold=60)
    ing, tag, n_ing, n_tag, group = toy_features(d)
    m = ContentOnly(d.train_csr, ing, tag, n_ing, n_tag)
    s = m.score_all(torch.arange(9)).numpy()
    for u in range(9):
        cold = [i for i in d.cold_idx if group[i] == u % 3]
        other = [i for i in d.cold_idx if group[i] != u % 3]
        assert s[u, cold].mean() > s[u, other].mean()
    assert np.isfinite(s).all()


def test_item_knn_scores_same_group_items_higher_and_cold_items_zero():
    from task2_recsys.hybrid import ItemKNN
    d = toy()
    group = toy_features(d)[4]
    s = ItemKNN(d.train_csr).score_all(torch.arange(9)).numpy()
    for u in range(9):
        warm = np.flatnonzero(d.warm_mask)
        same = [i for i in warm if group[i] == u % 3]
        other = [i for i in warm if group[i] != u % 3]
        assert s[u, same].mean() > s[u, other].mean()
    assert (s[:, d.cold_idx] == 0).all()                 # no likes, so no neighbour evidence


def test_blend_zscores_each_part_and_alpha_zero_keeps_the_base_ranking():
    from task2_recsys.hybrid import Blend
    d = toy()

    class Fixed:
        device = torch.device("cpu")
        def __init__(self, scale): self.scale = scale
        def score_all(self, users): return self.scale * torch.arange(d.n_items, dtype=torch.float32).repeat(len(users), 1)
        def score_items(self, users, items): return self.scale * items.float()

    users = torch.arange(3)
    a = Blend([(Fixed(1.0), 1.0), (Fixed(-5.0), 0.0)]).score_all(users)
    b = Blend([(Fixed(1000.0), 1.0)]).score_all(users)
    assert torch.allclose(a, b, atol=1e-4)               # z-scoring removes the scale; alpha 0 drops the part
    assert torch.equal(a.argsort(-1), Fixed(1.0).score_all(users).argsort(-1))


# --- relaxed relevance evaluation (task2_recsys/relaxed_eval.py) -------------

def test_name_tokens_drop_filler_and_jaccard_matches_by_hand():
    from task2_recsys.relaxed_eval import jaccard_rows, token_matrix, tokens
    names = ["the best chocolate chip cookies", "easy chocolate chip cookies",
             "chocolate chip cookie bars", "grilled salmon"]
    toks = [tokens(n) for n in names]
    assert toks[0] == {"chocolate", "chip", "cookies"}          # "the" and "best" are filler
    assert toks[0] == toks[1]                                   # "easy" is filler too
    X, sizes = token_matrix(toks)
    j = jaccard_rows(X, sizes, [0, 3], floor=0.0)
    assert j[0][1] == 1.0                                       # identical token sets
    assert abs(j[0][2] - 2 / 5) < 1e-6                          # {chocolate, chip} of 5 distinct
    assert 3 not in j[0] and j[3] == {}                         # no shared token at all


def test_relaxed_hit_needs_an_acceptance_member_in_the_top_k():
    from task2_recsys.relaxed_eval import rank_pass
    d = toy()
    users = np.arange(12)
    best = int(np.argmax(np.where(d.warm_mask, d.item_pop, -1)))
    # every held-out item declared the same dish as the single most popular allowed item
    all_m = {int(h): np.array([best]) for h in d.test_item[users]}
    none_m = {int(h): np.empty(0, dtype=int) for h in d.test_item[users]}
    a = rank_pass(Popularity(d.item_pop), d, users, all_m, batch_size=5)
    n = rank_pass(Popularity(d.item_pop), d, users, none_m, batch_size=5)
    assert (n["relaxed_rank"] == n["strict_rank"]).all()         # empty set = the strict metric
    assert (a["relaxed_rank"] <= a["strict_rank"]).all()         # relaxing can only help
    assert (a["acc_size"] <= 2).all() and (n["acc_size"] == 1).all()
    for row, u in enumerate(users):
        assert a["credited"][row] in (int(d.test_item[u]), best)


def test_masked_acceptance_members_cannot_be_credited():
    from task2_recsys.relaxed_eval import rank_pass
    d = toy()
    users = np.arange(6)
    # declare one of each user's own TRAIN positives (always masked) as the same dish
    members = {int(d.test_item[u]): np.array([int(d.train_csr[u].indices[0])]) for u in users}
    r = rank_pass(Popularity(d.item_pop), d, users, members, batch_size=3)
    assert (r["acc_size"] == 1).all()                            # the masked member was dropped
    assert (r["relaxed_rank"] == r["strict_rank"]).all()
