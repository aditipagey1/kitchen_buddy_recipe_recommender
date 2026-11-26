"""Word2Vec over ingredient co-occurrence, for soft ("near match") ingredient similarity.

    python -m task2_recsys.w2v        # trains and saves models/task2/ingredient_w2v.model

Each recipe's ingredient list is one sentence, so ingredients used in the same kinds of recipes end
up close together. This uses recipe CONTENT only, never interactions, so a cold recipe's ingredients
are legitimately visible. Shivam trains an equivalent model for Task 1; swap to his when it lands.
"""

import numpy as np
import pandas as pd

from data_pipeline.paths import PROCESSED_DIR
from task2_recsys.config import MODELS_DIR, SEED

MODEL_PATH = MODELS_DIR / "ingredient_w2v.model"
DIM = 100


def train_and_save() -> None:
    from gensim.models import Word2Vec
    lists = pd.read_parquet(PROCESSED_DIR / "recipes.parquet", columns=["ingredient_ids"])["ingredient_ids"]
    sentences = [[str(int(i)) for i in l] for l in lists if len(l) > 1]
    model = Word2Vec(sentences, vector_size=DIM, window=50, min_count=5, sg=1, negative=10,
                     epochs=5, workers=8, seed=SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(str(MODEL_PATH))
    print(f"trained on {len(sentences):,} recipes, vocabulary {len(model.wv):,} -> {MODEL_PATH}")


def load_vectors(n_ing: int):
    """(n_ing, DIM) unit-length ingredient vectors, or None if the model has not been trained."""
    if not MODEL_PATH.exists():
        return None
    from gensim.models import Word2Vec
    wv = Word2Vec.load(str(MODEL_PATH)).wv
    E = np.zeros((n_ing, wv.vector_size))
    for i in range(n_ing):
        if str(i) in wv:
            E[i] = wv[str(i)]
    return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)


def neighbours(topn: int = 5) -> dict[int, list[tuple[int, float]]]:
    """ingredient id -> [(near ingredient id, similarity)], for explaining near matches."""
    if not MODEL_PATH.exists():
        return {}
    from gensim.models import Word2Vec
    wv = Word2Vec.load(str(MODEL_PATH)).wv
    return {int(k): [(int(j), float(s)) for j, s in wv.most_similar(k, topn=topn)] for k in wv.index_to_key}


if __name__ == "__main__":
    train_and_save()
