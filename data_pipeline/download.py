"""Download the two raw datasets into ``data/raw/``.

Sources
-------
Food.com Recipe & Review Data (Kaggle ``shuyangli94/food-com-recipes-and-user-interactions``)
    Collected for Majumder et al., EMNLP 2019. Needs a Kaggle API token.
RecipePairs (Hugging Face ``lishuyang/recipepairs``, version 1.5.0)
    Released with Li et al., EMNLP 2022. Public, no credentials needed.

The script is idempotent: the processed copies live in ``data/processed/``.

Usage
-----
    python -m data_pipeline.download            # both sources
    python -m data_pipeline.download --only pairs
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from data_pipeline.paths import FOODCOM_DIR, PAIRS_DIR, RAW_DIR, ensure_dirs

KAGGLE_DATASET = "shuyangli94/food-com-recipes-and-user-interactions"
HF_REPO = "lishuyang/recipepairs"
HF_FILES = ["pairs.parquet", "recipes.parquet"]

# The Kaggle archive carries more than we need (it also ships pre-tokenized
# training files). These are the two we build the pipeline from; the download
# brings the whole archive and we only assert on these.
KAGGLE_EXPECTED = ["RAW_recipes.csv", "RAW_interactions.csv"]


def have_kaggle_credentials() -> bool:
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    config_dir = os.environ.get("KAGGLE_CONFIG_DIR", str(Path.home() / ".kaggle"))
    return (Path(config_dir) / "kaggle.json").exists()


def download_foodcom(force: bool = False) -> None:
    """Pull the Kaggle archive into ``data/raw/foodcom/``."""
    present = [f for f in KAGGLE_EXPECTED if (FOODCOM_DIR / f).exists()]
    if not force and len(present) == len(KAGGLE_EXPECTED):
        print(f"[foodcom] already present in {FOODCOM_DIR}, skipping")
        return

    if not have_kaggle_credentials():
        sys.exit("export KAGGLE_USERNAME and KAGGLE_KEY in your shell")

    # Imported lazily: the kaggle package authenticates eagerly on import in
    # some versions, which would break `--only pairs` on a machine with no token.
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    print(f"[foodcom] downloading {KAGGLE_DATASET} -> {FOODCOM_DIR} (~700 MB unzipped)")
    api.dataset_download_files(KAGGLE_DATASET, path=str(FOODCOM_DIR), unzip=True, quiet=False)

    missing = [f for f in KAGGLE_EXPECTED if not (FOODCOM_DIR / f).exists()]
    if missing:
        got = sorted(p.name for p in FOODCOM_DIR.iterdir())
        sys.exit(
            f"[foodcom] expected {missing} but the archive contained {got}.\n"
            "Kaggle may have renamed the files; update KAGGLE_EXPECTED and the "
            "loader in data_pipeline/build_processed.py."
        )


def download_pairs(force: bool = False) -> None:
    """Pull the RecipePairs parquet files into ``data/raw/recipepairs/``."""
    from huggingface_hub import hf_hub_download

    for name in HF_FILES:
        dest = PAIRS_DIR / name
        if dest.exists() and not force:
            print(f"[pairs] {name} already present, skipping")
            continue
        print(f"[pairs] downloading {HF_REPO}:{name}")
        cached = hf_hub_download(repo_id=HF_REPO, filename=name, repo_type="dataset")
        # Copy out of the HF cache so data/raw/ is self-describing and survives
        # a `huggingface-cli delete-cache`.
        shutil.copy2(cached, dest)


def _row_count(path: Path) -> str:
    """Row count for the manifest. Cheap for parquet, streamed for csv."""
    try:
        if path.suffix == ".parquet":
            import pyarrow.parquet as pq

            return f"{pq.ParquetFile(path).metadata.num_rows:,}"
        if path.suffix == ".csv":
            with path.open("rb") as fh:
                n = sum(chunk.count(b"\n") for chunk in iter(lambda: fh.read(1 << 22), b""))
            return f"{n - 1:,}"  # minus the header
    except Exception as exc:  # pragma: no cover - manifest is informational
        return f"? ({exc.__class__.__name__})"
    return "-"


def write_manifest() -> str:
    """Describe everything under data/raw/ and save it next to the files."""
    lines = ["# data/raw manifest", ""]
    lines.append(f"{'file':<58} {'size':>12} {'rows':>14}")
    for path in sorted(RAW_DIR.rglob("*")):
        if path.is_file() and path.name != "MANIFEST.txt":
            rel = path.relative_to(RAW_DIR).as_posix()
            size = f"{path.stat().st_size / 1e6:,.1f} MB"
            lines.append(f"{rel:<58} {size:>12} {_row_count(path):>14}")
    text = "\n".join(lines) + "\n"
    (RAW_DIR / "MANIFEST.txt").write_text(text)
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["foodcom", "pairs"], help="download one source only")
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    args = parser.parse_args()

    ensure_dirs()
    if args.only != "pairs":
        download_foodcom(force=args.force)
    if args.only != "foodcom":
        download_pairs(force=args.force)

    print()
    print(write_manifest())


if __name__ == "__main__":
    main()
