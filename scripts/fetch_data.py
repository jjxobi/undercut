from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from modeling import config
from modeling.ingest import fastf1_source
from scripts import build_dataset

PROCESSED_DIR = Path("data/processed")

# a missing or rejected F1 sign-in is a configuration problem, not a
# transient one. the workflow checks for this code so it stops retrying
# instead of waiting out a backoff that cannot help.
CONFIG_ERROR_EXIT_CODE = 2

# results come from Jolpica, laps from FastF1 -- independent sources. If
# results succeeded but laps came back mostly empty, that's the signature of
# a failed FastF1 fetch (a rejected F1 sign-in, rate limiting, a network
# hiccup), not a real absence of lap data, and merging it would silently
# overwrite good existing data.
MIN_LAP_COVERAGE_FRACTION = 0.5


def _season_round_pairs(frame: pd.DataFrame) -> set[tuple]:
    if "Season" not in frame.columns or "Round" not in frame.columns:
        return set()
    return set(zip(frame["Season"], frame["Round"], strict=False))


def _check_fetch_is_complete_enough(tables: dict[str, pd.DataFrame]) -> None:
    results_rounds = _season_round_pairs(tables["results"])
    laps_rounds = _season_round_pairs(tables["laps"])
    if results_rounds and len(laps_rounds) < len(results_rounds) * MIN_LAP_COVERAGE_FRACTION:
        raise RuntimeError(
            f"fetched results for {len(results_rounds)} round(s) but lap data for only {len(laps_rounds)} -- "
            "this looks like a failed FastF1 fetch, not real data. Check the log above for 401s or a "
            "failed Formula 1 sign-in before assuming a rate limit. Refusing to overwrite the existing "
            "processed data with this."
        )


def fetch(processed_dir: Path = PROCESSED_DIR, seasons: list[int] | None = None) -> dict[str, pd.DataFrame]:
    seasons = seasons if seasons is not None else [config.LAST_CONFIRMED_SEASON]
    print(f"pulling season(s) {seasons}...")
    tables = build_dataset.build(seasons, refresh=True)
    _check_fetch_is_complete_enough(tables)
    build_dataset.merge_and_write_tables(tables, seasons, processed_dir)
    print(f"fetched {len(tables['laps'])} lap row(s) across {len(tables['results'])} result row(s).")
    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description="Pull the latest results and lap data and merge them in")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument(
        "--seasons", type=int, nargs="*", default=None,
        help="seasons to re-fetch and merge in (default: just the current season)",
    )
    args = parser.parse_args()
    try:
        fetch(args.processed_dir, args.seasons)
    except fastf1_source.LivetimingAuthError as exc:
        print(f"cannot fetch lap data: {exc}", file=sys.stderr)
        raise SystemExit(CONFIG_ERROR_EXIT_CODE) from exc


if __name__ == "__main__":
    main()
