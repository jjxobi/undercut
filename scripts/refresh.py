from __future__ import annotations

import argparse
from pathlib import Path

from scripts import fetch_data, fit_models

PROCESSED_DIR = Path("data/processed")


def refresh(processed_dir: Path = PROCESSED_DIR, seasons: list[int] | None = None) -> None:
    fetch_data.fetch(processed_dir, seasons)
    fit_models.fit(processed_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-pull data and re-fit every model in one pass")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument(
        "--seasons", type=int, nargs="*", default=None,
        help="seasons to re-fetch and merge in (default: just the current season)",
    )
    args = parser.parse_args()
    refresh(args.processed_dir, args.seasons)


if __name__ == "__main__":
    main()
