"""Steps 3 and 5: swap-prediction data, the count baselines, and the context-aware scorer.

Every model answers the same question: given a base recipe, its target diet
categories and an ingredient `a` to replace, score every candidate `b`.
"""
import numpy as np
import pandas as pd
import torch
from torch import nn

from shared.metrics import rank_of_target
from task3_swaps.config import PROCESSED, SEED

MIN_COUNT = 3        # PMI only trusted for (a, b) seen in at least this many recipes
MIN_TARGET = 5       # candidate set: ingredients that are the target of >= 5 training swaps
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class SwapData:
    """Vocabulary, training counts, candidate set and the val/test queries."""

    def __init__(self, wv, recipes):
        self.vocab = list(wv.index_to_key)
        self.idx = {w: i for i, w in enumerate(self.vocab)}
        V = len(self.vocab)
        E = wv.vectors / np.linalg.norm(wv.vectors, axis=1, keepdims=True)
        self.E = E.astype(np.float32)

        swaps = pd.read_parquet(PROCESSED / "task3_swaps.parquet")
        swaps = swaps[swaps["method"].isin(["direct", "matched"])].copy()
        swaps["a"] = swaps["ingredient_from"].map(self.idx)
        swaps["b"] = swaps["ingredient_to"].map(self.idx)
        swaps["cats"] = swaps["categories"].map(lambda c: "|".join(sorted(c)))
        self.categories = sorted({c for cs in swaps["categories"] for c in cs})

        # Counts over unique (base, a, b), so a base with many target pairs counts once.
        train = swaps[swaps["split"] == "train"].drop_duplicates(["base_recipe_id", "a", "b"])
        C = np.zeros((V, V), dtype=np.float32)
        np.add.at(C, (train["a"].values, train["b"].values), 1)
        self.C = C
        self.c_a, self.c_b, self.N = C.sum(1), C.sum(0), C.sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            pmi = np.log(C * self.N / np.outer(self.c_a, self.c_b))
        self.pmi = np.where(C >= MIN_COUNT, pmi, 0).astype(np.float32)
        self.candidates = np.flatnonzero(self.c_b >= MIN_TARGET)
        self.is_candidate = np.zeros(V, dtype=bool)
        self.is_candidate[self.candidates] = True

        # Each base recipe's ingredient ids (context, and never suggested as a replacement).
        ingredients = recipes.set_index("id")["ingredients"]
        bases = swaps["base_recipe_id"].unique()
        self.base_row = {b: i for i, b in enumerate(bases)}
        self.base_ings = [np.array([self.idx[x] for x in ingredients[b]]) for b in bases]
        self.R_sum = np.stack([self.E[ix].sum(0) for ix in self.base_ings]).astype(np.float32)
        self.R_n = np.array([len(ix) for ix in self.base_ings], dtype=np.float32)

        self.swaps = swaps
        self.train = self.add_query_columns(train)
        self.queries = {s: self.make_queries(swaps[swaps["split"] == s]) for s in ("val", "test")}

    def add_query_columns(self, df):
        df = df.copy()
        df["row"] = df["base_recipe_id"].map(self.base_row)
        cat_ix = {c: i for i, c in enumerate(self.categories)}
        hot = np.zeros((len(df), len(self.categories)), dtype=np.float32)
        for i, cs in enumerate(df["categories"]):
            hot[i, [cat_ix[c] for c in cs]] = 1
        df["cat_hot"] = list(hot)
        return df

    def make_queries(self, df):
        """One row per (base, diet categories, a, true b), b restricted to the candidate set.
        `true_bs` lists all correct answers of the query, for filtered ranking."""
        df = df[self.is_candidate[df["b"].values]]
        method = df.groupby(["base_recipe_id", "cats", "a", "b"])["method"].agg(
            lambda m: "direct" if (m == "direct").any() else "matched")
        rows = method.reset_index()
        rows = rows.merge(df.drop_duplicates(["base_recipe_id", "cats"])[
            ["base_recipe_id", "cats", "categories"]], on=["base_recipe_id", "cats"])
        true_bs = rows.groupby(["base_recipe_id", "cats", "a"])["b"].agg(list).rename("true_bs")
        rows = rows.merge(true_bs.reset_index(), on=["base_recipe_id", "cats", "a"])
        rows["a_count"] = self.c_a[rows["a"].values]
        return self.add_query_columns(rows)

    def mask(self, scores, rows):
        """Remove non-candidates and the base recipe's own ingredients."""
        scores[:, ~self.is_candidate] = -np.inf
        for i, r in enumerate(rows):
            scores[i, self.base_ings[r]] = -np.inf
        return scores


def swap_rate(data):
    """P(a gets replaced | a is in a training base recipe): which ingredient to swap at all."""
    V = len(data.vocab)
    swapped = np.bincount(data.train.drop_duplicates(["base_recipe_id", "a"])["a"], minlength=V)
    contains = np.zeros(V)
    for b in data.swaps.loc[data.swaps["split"] == "train", "base_recipe_id"].unique():
        contains[data.base_ings[data.base_row[b]]] += 1
    return (swapped / np.maximum(contains, 1)).astype(np.float32)


# ---------------- baselines ----------------

def freq_scores(data, q):
    """Raw count of a -> b; ties broken by how often b is a replacement at all."""
    pop = data.c_b / (data.c_b.max() + 1)
    return data.mask(data.C[q["a"].values] + pop, q["row"].values)


def pmi_scores(data, q):
    """PMI for pairs seen >= MIN_COUNT times, then raw count, then popularity of b."""
    pop = data.c_b / (data.c_b.max() + 1)
    c = data.C[q["a"].values]
    p = data.pmi[q["a"].values]
    s = np.where(c >= MIN_COUNT, 2000 + p, np.where(c > 0, 1000 + c, 0)) + pop
    return data.mask(s, q["row"].values)


# ---------------- context-aware scorer ----------------

class Features(nn.Module):
    """Builds the feature vector for (a, b, base recipe, diet categories) on the GPU.

    [e_a, e_b, e_a*e_b, c, c*e_b, cos(a,b), log(1+count), pmi, categories]
    c = mean embedding of the other base ingredients. `loo` = 1 for training
    positives: their own (base, a, b) is removed from the counts so the count
    feature cannot just memorise the training label.
    `drop` zeroes feature blocks for ablations: "cats", "counts" (log count, pmi),
    "context" (c, c*e_b).
    """

    def __init__(self, E, C, n_categories, R_sum=None, R_n=None, drop=()):
        super().__init__()
        t = lambda x: torch.tensor(x, device=DEVICE)
        self.E, self.C = t(E), t(C)
        if R_sum is not None:
            self.R_sum, self.R_n = t(R_sum), t(R_n)
        self.c_a, self.c_b, self.N = self.C.sum(1), self.C.sum(0), float(C.sum())
        d = E.shape[1]
        self.dim = 5 * d + 3 + n_categories
        blocks = {"context": slice(3 * d, 5 * d), "counts": slice(5 * d + 1, 5 * d + 3),
                  "cats": slice(5 * d + 3, self.dim)}
        keep = torch.ones(self.dim, device=DEVICE)
        for name in drop:
            keep[blocks[name]] = 0
        self.keep = keep

    def forward(self, a, b, row, cats, loo):
        ctx = (self.R_sum[row] - self.E[a]) / (self.R_n[row] - 1).unsqueeze(-1)
        return self.combine(a, b, ctx, cats, loo)

    def combine(self, a, b, ctx, cats, loo):
        ea, eb = self.E[a], self.E[b]
        c = self.C[a, b] - loo
        pmi = torch.log(c.clamp(min=1) * (self.N - loo) /
                        ((self.c_a[a] - loo) * (self.c_b[b] - loo)).clamp(min=1))
        pmi = torch.where(c >= MIN_COUNT, pmi, torch.zeros_like(pmi))
        return torch.cat([ea, eb, ea * eb, ctx, ctx * eb, (ea * eb).sum(-1, keepdim=True),
                          torch.log1p(c).unsqueeze(-1), pmi.unsqueeze(-1), cats], dim=-1) * self.keep


def make_model(kind, dim):
    if kind == "logreg":
        return nn.Linear(dim, 1)
    return nn.Sequential(nn.Linear(dim, 128), nn.ReLU(), nn.Dropout(0.2),
                         nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 1))


def sample_negatives(data, n_neg, seed):
    """Per training positive, n_neg wrong replacements: 40% from a's real replacements in
    other recipes, 30% from a's embedding neighbours, 30% random candidates."""
    rng = np.random.default_rng(seed)
    cand = data.candidates
    top_repl = {a: cand[np.argsort(-data.C[a, cand])][:50] for a in data.train["a"].unique()}
    sims = data.E @ data.E[cand].T
    top_nbr = {a: cand[np.argsort(-sims[a])][:50] for a in data.train["a"].unique()}
    true = data.train.groupby(["row", "cats", "a"])["b"].agg(set)

    n_repl, n_nbr = int(0.4 * n_neg), int(0.3 * n_neg)
    neg_a, neg_b, neg_i = [], [], []
    for i, (row, cats, a) in enumerate(zip(data.train["row"], data.train["cats"], data.train["a"])):
        banned = true[(row, cats, a)] | set(data.base_ings[row])
        pool = np.concatenate([rng.choice(top_repl[a], n_repl), rng.choice(top_nbr[a], n_nbr),
                               rng.choice(cand, n_neg - n_repl - n_nbr)])
        for b in pool:
            while b in banned:
                b = rng.choice(cand)
            neg_a.append(a)
            neg_b.append(b)
            neg_i.append(i)
    return np.array(neg_a), np.array(neg_b), np.array(neg_i)


def train_ctx(data, kind, seed, val_q, n_neg=10, epochs=10, lr=1e-3, weight_decay=1e-5,
              batch=4096, drop=()):
    """Train one scorer; keep the epoch with the best validation MRR."""
    torch.manual_seed(seed)
    feats = Features(data.E, data.C, len(data.categories), data.R_sum, data.R_n, drop)
    model = make_model(kind, feats.dim).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    tr = data.train
    na, nb, ni = sample_negatives(data, n_neg, seed)
    a = np.concatenate([tr["a"].values, na])
    b = np.concatenate([tr["b"].values, nb])
    pos_rows = np.arange(len(tr))
    src = np.concatenate([pos_rows, ni])
    y = np.concatenate([np.ones(len(tr)), np.zeros(len(na))]).astype(np.float32)
    t = lambda x: torch.tensor(x, device=DEVICE)
    a, b, y = t(a), t(b), t(y)
    row, cats = t(tr["row"].values[src]), t(np.stack(tr["cat_hot"].values)[src])
    loo = y.clone()

    best, best_state, history = -1, None, []
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(y), device=DEVICE, generator=gen)
        for s in range(0, len(y), batch):
            ix = order[s:s + batch]
            logit = model(feats(a[ix], b[ix], row[ix], cats[ix], loo[ix])).squeeze(-1)
            loss = nn.functional.binary_cross_entropy_with_logits(logit, y[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
        val_mrr = float((1.0 / rank_rows(data, val_q, ctx_scorer(feats, model))).mean())
        history.append(val_mrr)
        if val_mrr > best:
            best = val_mrr
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return feats, model, history


def ctx_scorer(feats, model, chunk=64):
    """Wrap a trained model as a scores(data, q) function like the baselines."""
    @torch.no_grad()
    def scores(data, q):
        model.eval()
        cand = torch.tensor(data.candidates, device=DEVICE)
        K = len(cand)
        out = np.full((len(q), len(data.vocab)), -np.inf, dtype=np.float32)
        a_all = torch.tensor(q["a"].values, device=DEVICE)
        r_all = torch.tensor(q["row"].values, device=DEVICE)
        c_all = torch.tensor(np.stack(q["cat_hot"].values), device=DEVICE)
        for s in range(0, len(q), chunk):
            a, r, c = a_all[s:s + chunk], r_all[s:s + chunk], c_all[s:s + chunk]
            n = len(a)
            x = feats(a.repeat_interleave(K), cand.repeat(n), r.repeat_interleave(K),
                      c.repeat_interleave(K, dim=0), torch.zeros(n * K, device=DEVICE))
            out[s:s + n, data.candidates] = model(x).view(n, K).cpu().numpy()
        return data.mask(out, q["row"].values)
    return scores


def rank_rows(data, q, score_fn, chunk=2048):
    """Filtered rank of each row's true b under score_fn (ties broken at random)."""
    rng = np.random.default_rng(SEED)
    ranks = np.empty(len(q), dtype=np.int64)
    for s in range(0, len(q), chunk):
        part = q.iloc[s:s + chunk]
        sc = score_fn(data, part)
        for i, (b, tb) in enumerate(zip(part["b"].values, part["true_bs"].values)):
            ranks[s + i] = rank_of_target(sc[i], b, [x for x in tb if x != b], rng)
    return ranks
