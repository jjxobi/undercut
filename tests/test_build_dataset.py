from types import SimpleNamespace

import pandas as pd

from scripts import build_dataset

SCHEDULE = [
    {"round": "1", "raceName": "Bahrain Grand Prix", "date": "2023-03-05",
     "Circuit": {"circuitId": "bahrain"}}
]

RESULTS = [
    {"position": "1", "grid": "2", "status": "Finished",
     "Driver": {"driverId": "max_verstappen", "code": "VER"}}
]


def _patch_pipeline(monkeypatch):
    monkeypatch.setattr(build_dataset.fastf1_source, "check_livetiming_auth", lambda: None)
    monkeypatch.setattr(build_dataset.fastf1_source, "enable_cache", lambda: None)
    monkeypatch.setattr(build_dataset.fastf1_source, "prepare", lambda: None)
    monkeypatch.setattr(build_dataset.openf1_source, "prepare", lambda: None)
    monkeypatch.setattr(
        build_dataset.jolpica_source, "season_schedule", lambda season, refresh=False: SCHEDULE
    )
    monkeypatch.setattr(
        build_dataset.jolpica_source, "race_results", lambda season, rnd, refresh=False: RESULTS
    )
    fake_session = SimpleNamespace()
    monkeypatch.setattr(
        build_dataset.fastf1_source, "load_race_session",
        lambda season, rnd, race_date=None, refresh=False: fake_session,
    )
    monkeypatch.setattr(
        build_dataset.openf1_source, "load_race_session",
        lambda season, rnd, race_date, refresh=False: fake_session,
    )
    laps = pd.DataFrame({"Season": [2023], "Round": [1], "Driver": ["VER"], "Stint": [1],
                          "Compound": ["MEDIUM"], "LapNumber": [1],
                          "PitInTime": [pd.NaT], "PitOutTime": [pd.NaT]})
    monkeypatch.setattr(
        build_dataset.fastf1_source, "laps_frame", lambda session, season, rnd: laps
    )
    monkeypatch.setattr(
        build_dataset.openf1_source, "laps_frame", lambda session, season, rnd: laps
    )
    monkeypatch.setattr(
        build_dataset.fastf1_source, "track_status_frame",
        lambda session, season, rnd: pd.DataFrame({"Season": [2023], "Round": [1],
                                                     "Time": [pd.Timedelta(0)], "Status": ["1"]}),
    )
    monkeypatch.setattr(
        build_dataset.openf1_source, "track_status_frame",
        lambda session, season, rnd: pd.DataFrame({"Season": [2023], "Round": [1],
                                                     "Time": [pd.Timedelta(0)], "Status": ["1"]}),
    )
    monkeypatch.setattr(
        build_dataset.fastf1_source, "weather_frame",
        lambda session, season, rnd: pd.DataFrame({"Season": [2023], "Round": [1],
                                                     "AirTemp": [22.0]}),
    )
    monkeypatch.setattr(
        build_dataset.openf1_source, "weather_frame",
        lambda session, season, rnd: pd.DataFrame({"Season": [2023], "Round": [1],
                                                     "AirTemp": [22.0]}),
    )
    monkeypatch.setattr(
        build_dataset.lap_tables, "stints_frame",
        lambda laps_df: pd.DataFrame({"Season": [2023], "Round": [1], "Driver": ["VER"],
                                       "Stint": [1], "Compound": ["MEDIUM"], "StartLap": [1],
                                       "EndLap": [1], "StintLength": [1]}),
    )
    monkeypatch.setattr(
        build_dataset.lap_tables, "pit_stops_frame", lambda laps_df: pd.DataFrame()
    )


def test_build_returns_all_expected_tables(monkeypatch):
    _patch_pipeline(monkeypatch)

    tables = build_dataset.build([2023])

    assert set(tables) == {
        "laps", "track_status", "weather", "stints", "pit_stops", "schedule", "results"
    }
    assert len(tables["schedule"]) == 1
    assert tables["schedule"].iloc[0]["CircuitId"] == "bahrain"
    assert tables["results"].iloc[0]["Driver"] == "max_verstappen"
    assert tables["results"].iloc[0]["Position"] == 1


def test_build_results_include_driver_code(monkeypatch):
    _patch_pipeline(monkeypatch)

    tables = build_dataset.build([2023])

    assert tables["results"].iloc[0]["Code"] == "VER"


TWO_ROUND_SCHEDULE = [
    {"round": "1", "raceName": "Bahrain Grand Prix", "date": "2023-03-05",
     "Circuit": {"circuitId": "bahrain"}},
    {"round": "2", "raceName": "Saudi Arabian Grand Prix", "date": "2023-03-19",
     "Circuit": {"circuitId": "jeddah"}},
]


def test_build_skips_failed_session_but_keeps_schedule_and_results(monkeypatch, capsys):
    _patch_pipeline(monkeypatch)
    monkeypatch.setattr(
        build_dataset.jolpica_source, "season_schedule",
        lambda season, refresh=False: TWO_ROUND_SCHEDULE,
    )

    def failing_load_race_session(season, round_number, race_date=None, refresh=False):
        if round_number == 2:
            raise RuntimeError("session data unavailable")
        return SimpleNamespace()

    monkeypatch.setattr(
        build_dataset.fastf1_source, "load_race_session", failing_load_race_session
    )

    tables = build_dataset.build([2023])

    assert set(tables["schedule"]["Round"]) == {1, 2}
    assert set(tables["results"]["Round"]) == {1, 2}
    for name in ("laps", "track_status", "weather", "stints", "pit_stops"):
        assert 2 not in set(tables[name].get("Round", []))

    captured = capsys.readouterr()
    assert "skip 2023 round 2" in captured.out


def test_build_skips_race_when_laps_frame_fails_after_session_loads(monkeypatch, capsys):
    _patch_pipeline(monkeypatch)
    monkeypatch.setattr(
        build_dataset.jolpica_source, "season_schedule",
        lambda season, refresh=False: TWO_ROUND_SCHEDULE,
    )

    # load_race_session succeeds for every race and never raises - this
    # reproduces FastF1 sessions that load "successfully" but leave internal
    # data unset, so the real failure only surfaces later when a downstream
    # frame accessor touches the session.
    monkeypatch.setattr(
        build_dataset.fastf1_source, "load_race_session",
        lambda season, round_number, race_date=None, refresh=False: SimpleNamespace(),
    )

    def failing_laps_frame(session, season, round_number):
        if round_number == 2:
            raise RuntimeError("The data you are trying to access has not been loaded yet")
        return pd.DataFrame({"Season": [2023], "Round": [1], "Driver": ["VER"], "Stint": [1],
                              "Compound": ["MEDIUM"], "LapNumber": [1],
                              "PitInTime": [pd.NaT], "PitOutTime": [pd.NaT]})

    monkeypatch.setattr(build_dataset.fastf1_source, "laps_frame", failing_laps_frame)

    tables = build_dataset.build([2023])

    assert set(tables["schedule"]["Round"]) == {1, 2}
    assert set(tables["results"]["Round"]) == {1, 2}
    for name in ("laps", "track_status", "weather", "stints", "pit_stops"):
        assert 2 not in set(tables[name].get("Round", []))
    # laps for the untouched round 1 race must still be present - the fix
    # isolates the failure per-race rather than aborting the whole run.
    assert set(tables["laps"]["Round"]) == {1}

    captured = capsys.readouterr()
    assert "skip 2023 round 2" in captured.out


def test_write_tables_writes_parquet_files(tmp_path, monkeypatch):
    _patch_pipeline(monkeypatch)
    tables = build_dataset.build([2023])

    build_dataset.write_tables(tables, tmp_path)

    assert (tmp_path / "laps.parquet").exists()
    assert (tmp_path / "schedule.parquet").exists()
    round_trip = pd.read_parquet(tmp_path / "results.parquet")
    assert round_trip.iloc[0]["Driver"] == "max_verstappen"


def test_merge_and_write_tables_replaces_only_the_given_seasons(tmp_path):
    existing = pd.DataFrame({"Season": [2024, 2025], "Round": [1, 1], "Value": ["old-2024", "old-2025"]})
    existing.to_parquet(tmp_path / "laps.parquet", index=False)

    fresh = {"laps": pd.DataFrame({"Season": [2025], "Round": [1], "Value": ["new-2025"]})}
    build_dataset.merge_and_write_tables(fresh, seasons=[2025], out_dir=tmp_path)

    result = pd.read_parquet(tmp_path / "laps.parquet")
    assert set(result["Season"]) == {2024, 2025}
    assert result.loc[result["Season"] == 2025, "Value"].tolist() == ["new-2025"]
    assert result.loc[result["Season"] == 2024, "Value"].tolist() == ["old-2024"]


def test_merge_and_write_tables_writes_fresh_when_no_existing_file(tmp_path):
    fresh = {"laps": pd.DataFrame({"Season": [2026], "Round": [1], "Value": ["new-2026"]})}
    build_dataset.merge_and_write_tables(fresh, seasons=[2026], out_dir=tmp_path)

    result = pd.read_parquet(tmp_path / "laps.parquet")
    assert result["Value"].tolist() == ["new-2026"]


def test_build_passes_refresh_through_to_load_race_session(monkeypatch):
    # a local re-fetch must bypass openf1's cached session list too, or new
    # rounds resolve against a stale one and get skipped as not found
    _patch_pipeline(monkeypatch)
    seen = []
    monkeypatch.setattr(
        build_dataset.openf1_source, "load_race_session",
        lambda season, rnd, race_date, refresh=False: seen.append(refresh)
        or SimpleNamespace(),
    )

    build_dataset.build([2026], refresh=True)

    assert seen == [True]


def test_build_uses_openf1_from_2026():
    assert build_dataset._source_for_season(2026) is build_dataset.openf1_source
    assert build_dataset._source_for_season(2025) is build_dataset.fastf1_source


def test_build_does_not_require_an_f1_sign_in_for_an_openf1_season(monkeypatch):
    # a 2026 refresh never touches livetiming.formula1.com, so demanding
    # f1tv credentials for it would block the whole point of the move
    _patch_pipeline(monkeypatch)
    monkeypatch.setattr(
        build_dataset.fastf1_source, "prepare",
        lambda: (_ for _ in ()).throw(AssertionError("fastf1 must not be prepared for 2026")),
    )

    build_dataset.build([2026])


def test_build_prepares_the_fastf1_source_for_an_earlier_season(monkeypatch):
    _patch_pipeline(monkeypatch)
    prepared = []
    monkeypatch.setattr(build_dataset.fastf1_source, "prepare", lambda: prepared.append("fastf1"))

    build_dataset.build([2023])

    assert prepared == ["fastf1"]
