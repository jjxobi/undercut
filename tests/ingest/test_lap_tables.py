import pandas as pd

from modeling.ingest import lap_tables


def test_stints_frame_groups_by_driver_and_stint():
    laps = pd.DataFrame(
        {
            "Season": [2023, 2023, 2023, 2023],
            "Round": [5, 5, 5, 5],
            "Driver": ["VER", "VER", "VER", "VER"],
            "Stint": [1, 1, 2, 2],
            "Compound": ["MEDIUM", "MEDIUM", "HARD", "HARD"],
            "LapNumber": [1, 2, 3, 4],
        }
    )

    result = lap_tables.stints_frame(laps)

    assert len(result) == 2
    first = result[result["Stint"] == 1].iloc[0]
    assert first["Compound"] == "MEDIUM"
    assert first["StartLap"] == 1
    assert first["EndLap"] == 2
    assert first["StintLength"] == 2


def test_pit_stops_frame_keeps_only_rows_with_pit_in_time():
    # In real FastF1 data, PitInTime lands on the lap that pits in, while
    # PitOutTime lands on the following lap (the out-lap), never both on
    # the same row.
    laps = pd.DataFrame(
        {
            "Season": [2023, 2023],
            "Round": [5, 5],
            "Driver": ["VER", "VER"],
            "LapNumber": [10, 11],
            "Stint": [1, 2],
            "PitInTime": [pd.Timedelta(seconds=100), pd.NaT],
            "PitOutTime": [pd.NaT, pd.Timedelta(seconds=120)],
        }
    )

    result = lap_tables.pit_stops_frame(laps)

    assert len(result) == 1
    assert result.iloc[0]["LapNumber"] == 10
    assert result.iloc[0]["PitInTime"] == pd.Timedelta(seconds=100)
    assert result.iloc[0]["PitOutTime"] == pd.Timedelta(seconds=120)
