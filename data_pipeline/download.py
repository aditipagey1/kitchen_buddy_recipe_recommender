"""Download the two raw datasets into ``data/raw/``.

Food.com Recipe & Review Data -- Kaggle ``shuyangli94/food-com-recipes-and-user-interactions``,
collected for Majumder et al., EMNLP 2019. Needs a Kaggle API token.

RecipePairs 1.5.0 -- Hugging Face ``lishuyang/recipepairs``, released with
Li et al., EMNLP 2022. Public, no credentials.

Files already present are skipped, and nothing under ``data/raw/`` is edited
afterwards. Run ``--only pairs`` to fetch the public half without a Kaggle token.
"""

import argparse
import shutil
import sys

from data_pipeline.paths import FOODCOM_DIR, PAIRS_DIR, RAW_DIR

KAGGLE_DATASET = "shuyangli94/food-com-recipes-and-user-interactions"
KAGGLE_FILES = ["RAW_recipes.csv", "RAW_interactions.csv"]
HF_REPO = "lishuyang/recipepairs"
HF_FILES = ["pairs.parquet", "recipes.parquet"]

TOKEN_HELP = """\
Kaggle credentials not found. Create a token at
https://www.kaggle.com/settings -> API -> "Create New Token", then:

    mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/
    chmod 600 ~/.kaggle/kaggle.json
"""


def download_foodcom() -> None:
    if all((FOODCOM_DIR / f).exists() for f in KAGGLE_FILES):
        print(f"[foodcom] already present in {FOODCOM_DIR}, skipping")
        return

    # Imported here because the kaggle client authenticates on import, which
    # would break `--only pairs` on a machine with no token.
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    try:
        api.authenticate()
    except OSError:
        sys.exit(TOKEN_HELP)

    print(f"[foodcom] downloading {KAGGLE_DATASET} -> {FOODCOM_DIR}")
    FOODCOM_DIR.mkdir(parents=True, exist_ok=True)
    api.dataset_download_files(KAGGLE_DATASET, path=str(FOODCOM_DIR), unzip=True, quiet=False)

    missing = [f for f in KAGGLE_FILES if not (FOODCOM_DIR / f).exists()]
    if missing:
        sys.exit(f"[foodcom] {missing} not in the archive; got {sorted(p.name for p in FOODCOM_DIR.iterdir())}")


def download_pairs() -> None:
    from huggingface_hub import hf_hub_download

    PAIRS_DIR.mkdir(parents=True, exist_ok=True)
    for name in HF_FILES:
        dest = PAIRS_DIR / name
        if dest.exists():
            print(f"[pairs] {name} already present, skipping")
            continue
        print(f"[pairs] downloading {HF_REPO}:{name}")
        # Copied out of the HF cache so data/raw/ stays self-describing.
        shutil.copy2(hf_hub_download(HF_REPO, name, repo_type="dataset"), dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["foodcom", "pairs"], help="download one source only")
    args = parser.parse_args()

    if args.only != "pairs":
        download_foodcom()
    if args.only != "foodcom":
        download_pairs()

    print()
    for path in sorted(RAW_DIR.rglob("*")):
        if path.is_file():
            print(f"{path.relative_to(RAW_DIR).as_posix():<40} {path.stat().st_size / 1e6:>8,.1f} MB")


if __name__ == "__main__":
    main()
