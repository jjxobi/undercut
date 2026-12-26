from __future__ import annotations

import pandas as pd

# these are pure transforms over an already built laps frame, with nothing
# source-specific in them, so both the fastf1 and the openf1 paths use them


def stints_frame(laps: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        laps.groupby(["Season", "Round", "Driver", "Stint"])
        .agg(
            Compound=("Compound", "first"),
            StartLap=("LapNumber", "min"),
            EndLap=("LapNumber", "max"),
        )
        .reset_index()
    )
    grouped["StintLength"] = grouped["EndLap"] - grouped["StartLap"] + 1
    return grouped


def pit_stops_frame(laps: pd.DataFrame) -> pd.DataFrame:
    laps = laps.sort_values(["Season", "Round", "Driver", "LapNumber"]).copy()
    group_key = ["Season", "Round", "Driver"]
    laps["PitOutTime"] = laps.groupby(group_key)["PitOutTime"].shift(-1)
    stops = laps.loc[
        laps["PitInTime"].notna(),
        ["Season", "Round", "Driver", "LapNumber", "Stint", "PitInTime", "PitOutTime"],
    ].copy()
    return stops.reset_index(drop=True)
