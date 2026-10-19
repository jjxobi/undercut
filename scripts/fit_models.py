from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from scripts import (
    fit_degradation_model,
    fit_field_interaction_model,
    fit_hazard_model,
    run_evaluation,
    warm_cache,
)

PROCESSED_DIR = Path("data/processed")
EVALUATION_HISTORY_FILENAME = "evaluation_history.csv"
HISTORY_COLUMNS = ["refreshed_at", "n_driver_races", "mean_actual_regret_seconds", "mean_policy_regret_seconds"]

# a run that lands this much worse than the recent trend means the fetch or
# the fit picked up something broken, not that strategy got harder to call --
# ordinary race-to-race variation doesn't move the mean this far in one go
REGRESSION_THRESHOLD_FRACTION = 0.25
REGRESSION_HISTORY_WINDOW = 3


def _evaluation_summary_row(report: pd.DataFrame) -> dict:
    return {
        "refreshed_at": datetime.now(UTC).isoformat(),
        "n_driver_races": len(report),
        "mean_actual_regret_seconds": report["actual_regret_seconds"].mean(),
        "mean_policy_regret_seconds": report["policy_regret_seconds"].mean(),
    }


def _load_history(processed_dir: Path) -> pd.DataFrame:
    history_path = processed_dir / EVALUATION_HISTORY_FILENAME
    if history_path.exists():
        return pd.read_csv(history_path)
    return pd.DataFrame(columns=HISTORY_COLUMNS)


def _check_for_regression(history: pd.DataFrame, new_row: dict) -> None:
    if len(history) < REGRESSION_HISTORY_WINDOW:
        return
    baseline = history["mean_policy_regret_seconds"].tail(REGRESSION_HISTORY_WINDOW).mean()
    latest = new_row["mean_policy_regret_seconds"]
    if baseline > 0 and latest > baseline * (1 + REGRESSION_THRESHOLD_FRACTION):
        raise RuntimeError(
            f"mean policy regret came in at {latest:.1f}s, {(latest / baseline - 1):.0%} worse than the "
            f"trailing {REGRESSION_HISTORY_WINDOW}-run average of {baseline:.1f}s -- refusing to ship a "
            "model that regressed this much without a closer look."
        )


def fit(processed_dir: Path = PROCESSED_DIR) -> None:
    print("fitting degradation model...")
    degradation_coefficients = fit_degradation_model.run(processed_dir)
    degradation_coefficients.to_csv(processed_dir / fit_degradation_model.OUTPUT_FILENAME, index=False)

    print("fitting hazard model...")
    hazard_coefficients = fit_hazard_model.run(processed_dir)
    hazard_coefficients.to_csv(processed_dir / fit_hazard_model.OUTPUT_FILENAME, index=False)

    print("fitting field-interaction model...")
    field_interaction_coefficients = fit_field_interaction_model.run(processed_dir)
    field_interaction_coefficients.to_csv(processed_dir / fit_field_interaction_model.OUTPUT_FILENAME, index=False)

    print("running the evaluation pass...")
    report = run_evaluation.run(processed_dir)
    report.to_csv(processed_dir / run_evaluation.REPORT_FILENAME, index=False)

    history = _load_history(processed_dir)
    new_row = _evaluation_summary_row(report)
    print(f"evaluated {new_row['n_driver_races']} driver-races")
    print(f"mean actual regret vs. oracle: {new_row['mean_actual_regret_seconds']:.2f}s")
    print(f"mean policy regret vs. oracle: {new_row['mean_policy_regret_seconds']:.2f}s")
    if len(history) >= REGRESSION_HISTORY_WINDOW:
        baseline = history["mean_policy_regret_seconds"].tail(REGRESSION_HISTORY_WINDOW).mean()
        print(f"trailing {REGRESSION_HISTORY_WINDOW}-run policy regret average: {baseline:.2f}s")
    _check_for_regression(history, new_row)
    history = pd.DataFrame([new_row]) if history.empty else pd.concat(
        [history, pd.DataFrame([new_row])], ignore_index=True
    )
    history.to_csv(processed_dir / EVALUATION_HISTORY_FILENAME, index=False)

    print("warming the solve/compare cache for every circuit at its default race length...")
    warm = warm_cache.build(processed_dir)
    warm_cache.write(warm, processed_dir)

    print("refresh complete.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-fit every model and run the evaluation pass")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    args = parser.parse_args()
    fit(args.processed_dir)


if __name__ == "__main__":
    main()
