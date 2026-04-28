"""
preprocess_data.py
------------------
Downloads the BANKING77 train/test CSVs and applies text normalisation.

Usage:
    python scripts/preprocess_data.py \
        --train_url <url> \
        --test_url  <url> \
        --output_dir sample_data
"""

import argparse
import re
import urllib.request
from pathlib import Path

import pandas as pd

# ── Default URLs ───────────────────────────────────────────────────────────────
_BASE = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data"
DEFAULT_TRAIN_URL = f"{_BASE}/train.csv"
DEFAULT_TEST_URL  = f"{_BASE}/test.csv"


def download(url: str, dest: Path) -> None:
    """Download *url* to *dest* if it doesn't already exist."""
    if dest.exists():
        print(f"[skip] {dest} already exists.")
        return
    print(f"[download] {url} → {dest}")
    urllib.request.urlretrieve(url, dest)


def clean_text(series: pd.Series) -> pd.Series:
    """
    Apply text normalisation steps:
      1. Strip surrounding quotation marks
      2. Lowercase
      3. Collapse multiple whitespace characters into one
      4. Remove consecutive duplicate punctuation (e.g. '???' → '?')
    """
    return (
        series
        .str.strip('"')
        .str.lower()
        .str.replace(r'\s+', ' ', regex=True)
        .str.strip()
        .apply(
            lambda x: re.sub(r'([^\w\s])\1+', r'\1', x)
            if isinstance(x, str) else x
        )
    )


def preprocess(input_path: Path, output_path: Path) -> None:
    """Load CSV at *input_path*, clean the `text` column, write to *output_path*."""
    df = pd.read_csv(input_path)
    df['text'] = clean_text(df['text'])
    df.to_csv(output_path, index=False)
    print(f"[done] {len(df):,} rows → {output_path}")


def main(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for url, name in [(args.train_url, "train.csv"), (args.test_url, "test.csv")]:
        raw  = out_dir / f"raw_{name}"
        dest = out_dir / name
        download(url, raw)
        preprocess(raw, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and preprocess BANKING77 data.")
    parser.add_argument("--train_url",  default=DEFAULT_TRAIN_URL)
    parser.add_argument("--test_url",   default=DEFAULT_TEST_URL)
    parser.add_argument("--output_dir", default="sample_data")
    main(parser.parse_args())
