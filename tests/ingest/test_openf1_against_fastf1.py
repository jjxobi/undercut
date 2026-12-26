"""Compares openf1 derived 2026 laps against the committed fastf1 2026 data.

Formula 1 moved its live timing archive behind a paid subscription, so
fastf1 can no longer fetch new sessions. The committed data holds 2026
rounds 1 to 12, fetched with fastf1 before that happened, while openf1
covers 2023 onward and can produce all 23 rounds of 2026. The two sources
overlap on rounds 1 to 12, which is what makes this comparison possible;
round 1 is the round this test uses to check whether the openf1 mapping
agrees with the data the models were fitted on. Hits the live api, so it
is deselected unless asked for:

    pytest -m network tests/ingest/test_openf1_against_fastf1.py -v
"""

from pathlib import Path

import pandas as pd
import pytest

from modeling.ingest import jolpica_source, openf1_source

SEASON = 2026
ROUND = 1
PROCESSED = Path("data/processed/laps.parquet")

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def committed_laps():
    if not PROCESSED.exists():
        pytest.skip("no committed laps to compare against")
    laps = pd.read_parquet(PROCESSED)
    laps = laps[(laps["Season"] == SEASON) & (laps["Round"] == ROUND)]
    if laps.empty:
        pytest.skip(f"no committed laps for {SEASON} round {ROUND}")
    return laps


@pytest.fixture(scope="module")
def openf1_laps():
    schedule = jolpica_source.season_schedule(SEASON)
    race = next(r for r in schedule if int(r["round"]) == ROUND)
    session = openf1_source.load_race_session(SEASON, ROUND, race["date"])
    return openf1_source.laps_frame(session, SEASON, ROUND)


def test_the_same_drivers_appear(committed_laps, openf1_laps):
    # openf1 carries lap rows for drivers who never set a timed lap, so its
    # driver set can be larger. on 2026 round 1 it lists 22 against the
    # committed 20, the extra two having retired without a timed lap
    assert set(committed_laps["Driver"]) <= set(openf1_laps["Driver"])
    timed = openf1_laps[openf1_laps["LapTime"].notna()]
    assert set(timed["Driver"]) == set(committed_laps["Driver"])


def test_lap_counts_per_driver_agree(committed_laps, openf1_laps):
    theirs = committed_laps.groupby("Driver")["LapNumber"].max()
    ours = openf1_laps.groupby("Driver")["LapNumber"].max()
    assert (ours - theirs).abs().max() <= 1


def test_lap_times_agree_closely(committed_laps, openf1_laps):
    merged = openf1_laps.merge(
        committed_laps, on=["Driver", "LapNumber"], suffixes=("_openf1", "_fastf1")
    )
    assert len(merged) > 500
    delta = (
        merged["LapTime_openf1"].dt.total_seconds()
        - merged["LapTime_fastf1"].dt.total_seconds()
    ).abs()
    assert delta.median() < 0.01
    assert (delta > 1.0).mean() < 0.01


def test_stint_boundaries_and_compounds_agree(committed_laps, openf1_laps):
    # openf1's lap_start is the in-lap of the stop that created the stint, and
    # the mapping realigns that to fastf1's boundaries. measured on 2026 round
    # 1, all 1006 laps: compound, stint number and tyre age each match exactly,
    # so these are deliberately strict
    merged = openf1_laps.merge(
        committed_laps, on=["Driver", "LapNumber"], suffixes=("_openf1", "_fastf1")
    )
    assert (merged["Compound_openf1"] == merged["Compound_fastf1"]).mean() > 0.99
    assert (merged["Stint_openf1"].astype(float)
            == merged["Stint_fastf1"].astype(float)).mean() > 0.99
    assert (merged["TyreLife_openf1"] - merged["TyreLife_fastf1"]).abs().max() == 0


def test_the_same_laps_ran_under_a_hazard(committed_laps, openf1_laps):
    def hazard_laps(frame):
        status = frame["TrackStatus"].astype(str)
        hit = status.apply(lambda s: "4" in s or "6" in s)
        return set(frame.loc[hit, "LapNumber"])

    assert len(hazard_laps(committed_laps) ^ hazard_laps(openf1_laps)) <= 2


def test_the_same_laps_reach_the_degradation_fit(committed_laps, openf1_laps):
    """The composite filter is what matters, not IsAccurate on its own.

    fastf1 also drops most laps run under a virtual safety car, which the
    rebuilt IsAccurate does not, so the column alone agrees on about 90%. Those
    laps never reach a model regardless, because accurate_laps requires green
    track status too. Measured on 2026 round 1: 833 laps against 834, 98.5%.
    """
    merged = openf1_laps.merge(
        committed_laps, on=["Driver", "LapNumber"], suffixes=("_openf1", "_fastf1")
    )

    def selected(suffix):
        return (
            merged[f"IsAccurate_{suffix}"].astype(bool)
            & merged[f"LapTime_{suffix}"].notna()
            & merged[f"TyreLife_{suffix}"].notna()
            & (merged[f"TyreLife_{suffix}"] >= 1)
            & (merged[f"TrackStatus_{suffix}"].astype(str) == "1")
        )

    ours, theirs = selected("openf1"), selected("fastf1")
    assert (ours == theirs).mean() > 0.98
    assert abs(ours.sum() - theirs.sum()) <= 0.02 * theirs.sum()
