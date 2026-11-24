"""Ingredient embeddings and the soft similarity matrix behind ``soft_blend``.

Word2Vec is trained on recipes' ingredient lists, so ingredients used in the
same company end up close: cheddar is then a partial stand-in for parmesan.
Training recipes are the Task 1 train and val splits only - never test.

Run once; everything ``api.py`` needs lands in ``models/task1/``:

    python -m task1_retrieval.embeddings

That trains the model, tunes tau, gamma and lambda on the validation queries,
and saves the model, the similarity matrix and the chosen settings.
"""

import json

import numpy as np
import scipy.sparse as sp
from gensim.models import KeyedVectors, Word2Vec

from data_pipeline.paths import MODELS_DIR, SEED
from shared.metrics import recall_at_k
from task1_retrieval.evaluate import LAMBDAS, rank_queries

TASK1_DIR = MODELS_DIR / "task1"
W2V_PATH = TASK1_DIR / "ingredient_w2v.model"
SIM_PATH = TASK1_DIR / "similarity.npz"
CONFIG_PATH = TASK1_DIR / "config.json"

# Shivam.md suggests tau in {0.5, 0.6, 0.7}, but these vectors are globally close:
# at 0.7 every ingredient keeps 85 neighbours, which is not a near neighbour at all.
# The grid is extended upward and the neighbour count is printed with each row so
# the choice can be read off the evidence.
TAUS = (0.7, 0.8, 0.85, 0.9)
GAMMAS = (1, 2)


class _ShuffledLists:
    """The ingredient lists, in a fresh random order on every pass.

    Food.com lists ingredients in no meaningful order, so the window should not
    learn anything from their position.
    """

    def __init__(self, docs, seed=SEED):
        self.docs = docs
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        for doc in self.docs:
            self.rng.shuffle(doc)
            yield list(doc)


def ingredient_corpus(recipes, split_names=("train", "val")):
    """Ingredient names per recipe, for the given sides of the Task 1 split.

    Ingredients are taken through their vocabulary ids, so the tokens are exactly
    the names every other part of the system uses.
    """
    from shared.io import load_split, load_vocab
    from task1_retrieval.queries import split_ids

    names = load_vocab("ingredient")["id_to_ingredient"]
    keep = set().union(*(split_ids(s) for s in split_names))
    lists = recipes.loc[recipes["recipe_id"].isin(keep), "ingredient_ids"]
    return [[names[i] for i in ids] for ids in lists]


def train_w2v(recipes, save=True, **kwargs):
    """Skip-gram Word2Vec over the ingredient lists; returns the word vectors.

    ``workers=1`` is slower but makes the run reproducible from the seed alone.
    """
    params = dict(vector_size=100, window=50, min_count=5, sg=1, epochs=10,
                  seed=SEED, workers=1)
    params.update(kwargs)
    model = Word2Vec(_ShuffledLists(ingredient_corpus(recipes)), **params)
    if save:
        TASK1_DIR.mkdir(parents=True, exist_ok=True)
        model.wv.save(str(W2V_PATH))
    return model.wv


def load_w2v():
    """The saved ingredient vectors (also shared with Task 3)."""
    return KeyedVectors.load(str(W2V_PATH))


def similarity_matrix(kv, names, tau=0.6, gamma=1, block=1024):
    """Sparse ingredient-by-ingredient similarity: ``max(0, cos) ** gamma`` for
    neighbours at or above ``tau``, 1 on the diagonal, 0 everywhere else.

    Ingredients with no vector (too rare to train on) keep only their diagonal,
    so they fall back to exact matching.
    """
    vectors = np.zeros((len(names), kv.vector_size), dtype=np.float32)
    for i, name in enumerate(names):
        if name in kv:
            vectors[i] = kv[name]
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
    rows = []
    for start in range(0, len(names), block):
        cos = vectors[start:start + block] @ vectors.T
        rows.append(sp.csr_matrix(np.where(cos >= tau, np.maximum(cos, 0.0) ** gamma, 0.0)))
    sim = sp.vstack(rows, format="csr")
    sim.setdiag(0.0)
    sim.eliminate_zeros()
    return (sim + sp.identity(len(names), dtype=np.float32, format="csr")).tocsr()


def tune_soft(pool, queries, kv, names, taus=TAUS, gammas=GAMMAS, lams=LAMBDAS, k=10):
    """Grid search tau, gamma and lambda on the validation queries.

    Returns ``(config, grid)``: the best settings and every combination's
    recall@k. One matmul per (tau, gamma), because the lambda grid rides along.
    """
    grid = {}
    for tau in taus:
        for gamma in gammas:
            sim = similarity_matrix(kv, names, tau, gamma)
            ranked = rank_queries(pool, queries, "soft_blend", lams=lams, sim=sim)
            for lam, ranks in ranked.items():
                grid[(tau, gamma, lam)] = recall_at_k(ranks, k)
            print(f"  tau {tau}, gamma {gamma} ({(sim.getnnz(axis=1) - 1).mean():.1f} "
                  f"neighbours per ingredient): " +
                  ", ".join(f"lambda {lam} {grid[(tau, gamma, lam)]:.4f}" for lam in lams))
    tau, gamma, lam = max(grid, key=grid.get)
    print(f"  chosen: tau {tau}, gamma {gamma}, lambda {lam} (recall@{k} {grid[(tau, gamma, lam)]:.4f})")
    return {"tau": tau, "gamma": gamma, "lambda": lam}, grid


def save_soft_model(sim, config):
    """Write the similarity matrix and the chosen settings next to the vectors."""
    TASK1_DIR.mkdir(parents=True, exist_ok=True)
    sp.save_npz(SIM_PATH, sim)
    CONFIG_PATH.write_text(json.dumps(config, indent=2) + "\n")


def load_soft_model():
    """``(sim, config)`` as saved by ``save_soft_model``."""
    return sp.load_npz(SIM_PATH), json.loads(CONFIG_PATH.read_text())


def main():
    from data_pipeline.paths import SEED as seed
    from shared.io import load_recipes, load_vocab
    from task1_retrieval.queries import make_pantry_queries, split_ids
    from task1_retrieval.retrieval import Pool

    recipes, vocab = load_recipes(), load_vocab("ingredient")
    names = vocab["id_to_ingredient"]
    print(f"training Word2Vec on the train and val recipes (seed {seed})")
    kv = train_w2v(recipes)
    print(f"  {len(kv)} ingredients have vectors; saved to {W2V_PATH}")
    pool = Pool(recipes, vocab["freq"])
    val = make_pantry_queries(recipes, split_ids("val"), 0.5, seed, n=2000)
    print("tuning soft_blend on 2,000 masked_0.5 validation queries")
    config, _ = tune_soft(pool, val, kv, names)
    save_soft_model(similarity_matrix(kv, names, config["tau"], config["gamma"]), config)
    print(f"  saved {SIM_PATH.name} and {CONFIG_PATH.name}")


if __name__ == "__main__":
    main()
