import json

import pandas as pd
import pytest
import requests

from modeling.degradation import circuit_variants
from modeling.ingest import openf1_source


class _FakeResponse:
    def __init__(self, payload, status_code=200, headers=None):
        self._payload = payload
        self.status_code = status_code
        self.headers = headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(
                f"{self.status_code} Client Error", response=self
            )

    def json(self):
        return self._payload


STINTS_PAYLOAD = [
    {"session_key": 11234, "driver_number": 1, "stint_number": 1, "lap_start": 1,
     "lap_end": 17, "compound": "MEDIUM", "tyre_age_at_start": 0},
]


@pytest.fixture(autouse=True)
def _no_sleeping(monkeypatch):
    # the throttle and the backoff both sleep; no test should wait on them
    monkeypatch.setattr(openf1_source.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(openf1_source, "_last_request_at", 0.0)


def test_get_json_fetches_and_caches(tmp_path, monkeypatch):
    monkeypatch.setattr(openf1_source, "CACHE_DIR", tmp_path)
    calls = []

    def fake_get(url, timeout):
        calls.append(url)
        return _FakeResponse(STINTS_PAYLOAD)

    monkeypatch.setattr(openf1_source.requests, "get", fake_get)

    payload = openf1_source._get_json("stints?session_key=11234", "stints_11234")

    assert payload == STINTS_PAYLOAD
    assert calls == ["https://api.openf1.org/v1/stints?session_key=11234"]
    assert (tmp_path / "stints_11234.json").exists()


def test_get_json_uses_cache_without_network_call(tmp_path, monkeypatch):
    monkeypatch.setattr(openf1_source, "CACHE_DIR", tmp_path)
    (tmp_path / "stints_11234.json").write_text(json.dumps(STINTS_PAYLOAD))

    def fail_get(*args, **kwargs):
        raise AssertionError("should not hit network when cache exists")

    monkeypatch.setattr(openf1_source.requests, "get", fail_get)

    assert openf1_source._get_json("stints?session_key=11234", "stints_11234") == STINTS_PAYLOAD


def test_get_json_refresh_bypasses_cache(tmp_path, monkeypatch):
    # the monthly refresh must re-pull the current season rather than serve a
    # cached copy of a race that was still being written when it was cached
    monkeypatch.setattr(openf1_source, "CACHE_DIR", tmp_path)
    (tmp_path / "stints_11234.json").write_text(json.dumps([]))
    monkeypatch.setattr(
        openf1_source.requests, "get", lambda url, timeout: _FakeResponse(STINTS_PAYLOAD)
    )

    payload = openf1_source._get_json("stints?session_key=11234", "stints_11234", refresh=True)

    assert payload == STINTS_PAYLOAD


def test_get_json_retries_on_rate_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(openf1_source, "CACHE_DIR", tmp_path)
    responses = [_FakeResponse({}, status_code=429), _FakeResponse(STINTS_PAYLOAD)]
    monkeypatch.setattr(
        openf1_source.requests, "get", lambda url, timeout: responses.pop(0)
    )

    assert openf1_source._get_json("stints?session_key=11234", "s") == STINTS_PAYLOAD
    assert responses == []


def test_get_json_raises_on_a_client_error(tmp_path, monkeypatch):
    # a 404 on race control means the round has no usable data, and
    # build_dataset's per-round handler turns that into a skip line
    monkeypatch.setattr(openf1_source, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(
        openf1_source.requests, "get", lambda url, timeout: _FakeResponse({}, status_code=404)
    )

    with pytest.raises(requests.exceptions.HTTPError):
        openf1_source._get_json("race_control?session_key=1", "rc_1")


def test_get_json_throttles_between_requests(tmp_path, monkeypatch):
    # the free tier allows 30 requests a minute and a season refresh makes
    # about 170, so every request has to wait its turn
    monkeypatch.setattr(openf1_source, "CACHE_DIR", tmp_path)
    slept = []
    monkeypatch.setattr(openf1_source.time, "sleep", lambda seconds: slept.append(seconds))
    monkeypatch.setattr(openf1_source.time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(openf1_source, "_last_request_at", 99.0)
    monkeypatch.setattr(
        openf1_source.requests, "get", lambda url, timeout: _FakeResponse(STINTS_PAYLOAD)
    )

    openf1_source._get_json("stints?session_key=1", "s")

    assert slept and slept[0] == pytest.approx(1.1, abs=0.01)


SESSIONS_PAYLOAD = [
    {"session_key": 11261, "session_name": "Race", "year": 2026,
     "date_start": "2026-04-12T15:00:00+00:00", "circuit_short_name": "Sakhir"},
    {"session_key": 11234, "session_name": "Race", "year": 2026,
     "date_start": "2026-03-08T04:00:00+00:00", "circuit_short_name": "Melbourne"},
    {"session_key": 11245, "session_name": "Race", "year": 2026,
     "date_start": "2026-03-15T07:00:00+00:00", "circuit_short_name": "Shanghai"},
]


def _payload_for(path):
    if path.startswith("sessions"):
        return SESSIONS_PAYLOAD
    if path.startswith("stints"):
        return STINTS_PAYLOAD
    return []


def test_load_race_session_matches_the_round_by_date(tmp_path, monkeypatch):
    # openf1 keys sessions by session_key, and list order cannot be trusted
    # across a cancelled or rescheduled round, so the race date is the key
    monkeypatch.setattr(openf1_source, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(
        openf1_source, "_get_json",
        lambda path, cache_key, refresh=False: _payload_for(path),
    )

    session = openf1_source.load_race_session(2026, 2, "2026-03-15")

    assert session.session_key == 11245
    assert session.date_start == pd.Timestamp("2026-03-15T07:00:00+00:00")


def test_load_race_session_ignores_a_stub_session_that_never_ran(tmp_path, monkeypatch):
    # openf1 keeps sessions for races that were cancelled or moved, and they
    # sit in the list ahead of real rounds, so the first entry is not round 1
    monkeypatch.setattr(openf1_source, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(
        openf1_source, "_get_json",
        lambda path, cache_key, refresh=False: _payload_for(path),
    )

    session = openf1_source.load_race_session(2026, 1, "2026-03-08")

    assert session.session_key == 11234
    assert session.session_key != 11261


def test_load_race_session_fetches_every_feed_it_needs(tmp_path, monkeypatch):
    monkeypatch.setattr(openf1_source, "CACHE_DIR", tmp_path)
    requested = []

    def fake_get_json(path, cache_key, refresh=False):
        requested.append(path.split("?")[0])
        return _payload_for(path)

    monkeypatch.setattr(openf1_source, "_get_json", fake_get_json)

    session = openf1_source.load_race_session(2026, 1, "2026-03-08")

    assert requested[0] == "sessions"
    assert set(requested[1:]) == {
        "laps", "stints", "pit", "weather", "race_control", "position", "drivers"
    }
    assert session.stints == STINTS_PAYLOAD


def test_load_race_session_raises_when_no_session_matches_the_date(tmp_path, monkeypatch):
    monkeypatch.setattr(openf1_source, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(
        openf1_source, "_get_json",
        lambda path, cache_key, refresh=False: _payload_for(path),
    )

    with pytest.raises(openf1_source.SessionNotFound, match="2026-04-01"):
        openf1_source.load_race_session(2026, 3, "2026-04-01")


def test_load_race_session_refuses_a_season_openf1_does_not_cover(tmp_path, monkeypatch):
    # openf1 has nothing before 2023, and a silent empty frame there would
    # look like a failed fetch rather than a source that was never going to work
    monkeypatch.setattr(openf1_source, "CACHE_DIR", tmp_path)

    with pytest.raises(ValueError, match="2023"):
        openf1_source.load_race_session(2019, 1, "2019-03-17")


LAPS_START = pd.Timestamp("2026-03-08T04:00:00+00:00")


def _lap(driver_number, lap_number, offset, duration, sectors, is_pit_out_lap=False):
    return {
        "driver_number": driver_number,
        "lap_number": lap_number,
        "date_start": (LAPS_START + pd.Timedelta(seconds=offset)).isoformat(),
        "lap_duration": duration,
        "duration_sector_1": sectors[0],
        "duration_sector_2": sectors[1],
        "duration_sector_3": sectors[2],
        "is_pit_out_lap": is_pit_out_lap,
    }


def _session(**overrides):
    base = {
        "session_key": 11234,
        "date_start": LAPS_START,
        "laps": [
            _lap(1, 1, 0, 96.0, (40.0, 18.0, 38.0)),
            _lap(1, 2, 96, 95.0, (39.5, 18.0, 37.5)),
        ],
        "stints": [
            {"driver_number": 1, "stint_number": 1, "lap_start": 1, "lap_end": 2,
             "compound": "MEDIUM", "tyre_age_at_start": 0},
        ],
        "pit": [],
        "weather": [],
        "race_control": [
            {"date": LAPS_START.isoformat(), "category": "SessionStatus",
             "message": "SESSION STARTED", "flag": None, "scope": None, "sector": None},
        ],
        "position": [
            {"date": LAPS_START.isoformat(), "driver_number": 1, "position": 3},
        ],
        "drivers": [{"driver_number": 1, "name_acronym": "VER"}],
    }
    base.update(overrides)
    return openf1_source.RaceSession(**base)


def test_laps_frame_maps_the_core_columns():
    frame = openf1_source.laps_frame(_session(), 2026, 1)

    first = frame.iloc[0]
    assert list(frame.columns)[:4] == ["Season", "Round", "Driver", "LapNumber"]
    assert first["Season"] == 2026
    assert first["Round"] == 1
    assert first["Driver"] == "VER"
    assert first["LapTime"] == pd.Timedelta(seconds=96.0)
    assert first["LapStartTime"] == pd.Timedelta(0)
    assert first["Time"] == pd.Timedelta(seconds=96.0)


def test_laps_frame_counts_tyre_life_including_the_current_lap():
    # accurate_laps requires TyreLife of at least 1, so a fresh tyre's first
    # lap is 1, not 0
    frame = openf1_source.laps_frame(_session(), 2026, 1)

    assert list(frame["TyreLife"]) == [1, 2]
    assert list(frame["Compound"]) == ["MEDIUM", "MEDIUM"]
    assert list(frame["Stint"]) == [1, 1]


def test_laps_frame_carries_a_used_tyres_age_into_the_stint():
    session = _session(stints=[
        {"driver_number": 1, "stint_number": 2, "lap_start": 1, "lap_end": 2,
         "compound": "HARD", "tyre_age_at_start": 6},
    ])

    frame = openf1_source.laps_frame(session, 2026, 1)

    assert list(frame["TyreLife"]) == [7, 8]


def test_laps_frame_puts_the_pit_in_on_the_stop_lap_and_the_out_on_the_next():
    # fastf1's convention, which pit_stops_frame relies on when it shifts the
    # out time back by one to land both on a single stop row
    session = _session(
        laps=[
            _lap(1, 1, 0, 96.0, (40.0, 18.0, 38.0)),
            _lap(1, 2, 96, 120.0, (40.0, 42.0, 38.0)),
            _lap(1, 3, 216, 97.0, (40.0, 19.0, 38.0), is_pit_out_lap=True),
        ],
        stints=[
            {"driver_number": 1, "stint_number": 1, "lap_start": 1, "lap_end": 2,
             "compound": "MEDIUM", "tyre_age_at_start": 0},
            {"driver_number": 1, "stint_number": 2, "lap_start": 3, "lap_end": 3,
             "compound": "HARD", "tyre_age_at_start": 0},
        ],
        pit=[{
            "driver_number": 1, "lap_number": 2, "pit_duration": 20.0,
            "date": (LAPS_START + pd.Timedelta(seconds=190)).isoformat(),
        }],
    )

    frame = openf1_source.laps_frame(session, 2026, 1)

    assert frame.loc[frame["LapNumber"] == 2, "PitInTime"].iloc[0] == pd.Timedelta(seconds=190)
    assert pd.isna(frame.loc[frame["LapNumber"] == 2, "PitOutTime"].iloc[0])
    assert frame.loc[frame["LapNumber"] == 3, "PitOutTime"].iloc[0] == pd.Timedelta(seconds=210)


def test_laps_frame_marks_pit_laps_as_not_accurate():
    session = _session(
        laps=[
            _lap(1, 1, 0, 96.0, (40.0, 18.0, 38.0)),
            _lap(1, 2, 96, 120.0, (40.0, 42.0, 38.0)),
            _lap(1, 3, 216, 97.0, (40.0, 19.0, 38.0), is_pit_out_lap=True),
        ],
        stints=[
            {"driver_number": 1, "stint_number": 1, "lap_start": 1, "lap_end": 3,
             "compound": "MEDIUM", "tyre_age_at_start": 0},
        ],
        pit=[{
            "driver_number": 1, "lap_number": 2, "pit_duration": 20.0,
            "date": (LAPS_START + pd.Timedelta(seconds=190)).isoformat(),
        }],
    )

    frame = openf1_source.laps_frame(session, 2026, 1)

    # lap 1 is the standing start, lap 2 is the in-lap, lap 3 the out-lap
    assert list(frame["IsAccurate"]) == [False, False, False]


def test_laps_frame_marks_a_lap_with_a_missing_sector_as_not_accurate():
    session = _session(laps=[
        _lap(1, 1, 0, 96.0, (40.0, 18.0, 38.0)),
        _lap(1, 2, 96, 95.0, (39.5, None, 37.5)),
    ])

    frame = openf1_source.laps_frame(session, 2026, 1)

    # lap 1 is the standing start; lap 2 is missing a sector time
    assert list(frame["IsAccurate"]) == [False, False]


def test_laps_frame_marks_the_standing_start_lap_as_not_accurate():
    # lap 1 begins on the grid, so its start time is not a flying lap start.
    # fastf1 excludes it, and checking against the committed 2026 round 1 data
    # showed this accounts for 20 of the laps it drops
    frame = openf1_source.laps_frame(_session(), 2026, 1)

    assert list(frame["LapNumber"]) == [1, 2]
    assert list(frame["IsAccurate"]) == [False, True]


def test_laps_frame_takes_position_from_the_last_update_before_the_lap_ended():
    session = _session(position=[
        {"date": LAPS_START.isoformat(), "driver_number": 1, "position": 3},
        {"date": (LAPS_START + pd.Timedelta(seconds=150)).isoformat(),
         "driver_number": 1, "position": 2},
    ])

    frame = openf1_source.laps_frame(session, 2026, 1)

    assert list(frame["Position"]) == [3, 2]


def test_laps_frame_tolerates_a_null_lap_start_time_in_the_position_merge():
    # a null date_start makes LapStartTime and Time both NaT, and
    # merge_asof raises on a NaT join key, so that row has to be excluded
    # from the merge and restored afterwards rather than crash the join
    session = _session(
        laps=[
            _lap(1, 1, 0, 96.0, (40.0, 18.0, 38.0)),
            {**_lap(1, 2, 96, 95.0, (39.5, 18.0, 37.5)), "date_start": None},
        ],
        position=[
            {"date": LAPS_START.isoformat(), "driver_number": 1, "position": 3},
            {"date": (LAPS_START + pd.Timedelta(seconds=150)).isoformat(),
             "driver_number": 1, "position": 2},
        ],
    )

    frame = openf1_source.laps_frame(session, 2026, 1)

    assert len(frame) == 2
    assert frame.loc[frame["LapNumber"] == 1, "Position"].iloc[0] == 3
    assert pd.isna(frame.loc[frame["LapNumber"] == 2, "Position"].iloc[0])


def test_laps_frame_puts_a_green_lap_at_exactly_one():
    # accurate_laps tests TrackStatus == "1" exactly, so anything else here
    # silently drops the lap from the degradation fit
    frame = openf1_source.laps_frame(_session(), 2026, 1)

    assert list(frame["TrackStatus"]) == ["1", "1"]


def test_laps_frame_records_a_hazard_on_the_lap_it_started():
    session = _session(race_control=[
        {"date": LAPS_START.isoformat(), "category": "SessionStatus",
         "message": "SESSION STARTED", "flag": None, "scope": None, "sector": None},
        {"date": (LAPS_START + pd.Timedelta(seconds=120)).isoformat(),
         "category": "SafetyCar", "message": "VSC DEPLOYED",
         "flag": None, "scope": None, "sector": None},
    ])

    frame = openf1_source.laps_frame(session, 2026, 1)

    assert list(frame["TrackStatus"]) == ["1", "16"]


def test_laps_frame_drops_a_driver_with_no_acronym():
    # a laps row that cannot be keyed to a driver code cannot be joined
    # against results, and position_gap merges on exactly that
    session = _session(drivers=[])

    frame = openf1_source.laps_frame(session, 2026, 1)

    assert len(frame) == 0


def test_laps_frame_carries_the_sector_times_circuit_variants_needs():
    # circuit_variants._representative_laps drops any lap missing a sector
    # time before it ever builds a signature. leaving these columns out of
    # the frame silently zeroes out circuit-variant detection, and with it
    # the degradation and hazard model fits, for every season on this source
    frame = openf1_source.laps_frame(_session(), 2026, 1)

    for column in ("Sector1Time", "Sector2Time", "Sector3Time"):
        assert column in frame.columns
        # resolution varies by pandas version; circuit_variants only needs
        # .dt.total_seconds() to work, which any timedelta resolution supports
        assert frame[column].dtype.kind == "m"


def test_lap_columns_cover_every_sector_time_column_circuit_variants_needs():
    # regression guard: if circuit_variants ever grows a new required column,
    # this fails loudly instead of a season quietly vanishing from both fits
    assert set(circuit_variants.SECTOR_TIME_COLUMNS) <= set(openf1_source.LAP_COLUMNS)


def test_laps_frame_returns_continuous_dtypes_for_the_degradation_formula():
    # the degradation model fits "CorrectedLapTimeSeconds ~ TyreLife +
    # TyreLifeSquared + TrackTemp + C(Driver)" with patsy. a column that
    # arrives as object dtype, even one holding only numbers, gets read as
    # categorical rather than continuous, one dummy per distinct tyre age,
    # which drops the quadratic wear term and changes the model silently
    frame = openf1_source.laps_frame(_session(), 2026, 1)

    assert frame["Stint"].dtype == "float64"
    assert frame["TyreLife"].dtype == "float64"


def test_laps_frame_keeps_tyre_life_as_float_when_a_lap_has_no_stint():
    # a lap outside every stint range leaves TyreLife null rather than
    # dropping the row, and that null path must not be the one that drags
    # the column back to object dtype
    session = _session(stints=[])

    frame = openf1_source.laps_frame(session, 2026, 1)

    assert frame["TyreLife"].dtype == "float64"
    assert frame["TyreLife"].isna().all()


def test_weather_frame_maps_the_columns_the_models_read():
    session = _session(weather=[{
        "date": LAPS_START.isoformat(), "air_temperature": 23.1,
        "track_temperature": 36.2, "rainfall": 0, "humidity": 55.8,
        "pressure": 1013.7, "wind_speed": 1.8, "wind_direction": 114,
    }])

    frame = openf1_source.weather_frame(session, 2026, 1)

    row = frame.iloc[0]
    assert row["Season"] == 2026
    assert row["Round"] == 1
    assert row["AirTemp"] == 23.1
    assert row["TrackTemp"] == 36.2
    assert row["Rainfall"] == 0
    assert row["Time"] == pd.Timedelta(0)


def test_track_status_frame_has_the_shape_hazard_event_starts_reads():
    session = _session(race_control=[
        {"date": LAPS_START.isoformat(), "category": "SessionStatus",
         "message": "SESSION STARTED", "flag": None, "scope": None, "sector": None},
        {"date": (LAPS_START + pd.Timedelta(seconds=120)).isoformat(),
         "category": "SafetyCar", "message": "SAFETY CAR DEPLOYED",
         "flag": None, "scope": None, "sector": None},
    ])

    frame = openf1_source.track_status_frame(session, 2026, 1)

    assert list(frame.columns) == ["Season", "Round", "Time", "Status"]
    assert list(frame["Status"]) == ["1", "4"]


def test_track_status_frame_raises_when_race_control_is_missing():
    # two of the 25 race sessions in 2026 answer 404 for race control.
    # writing null statuses would quietly drop those laps from the
    # degradation fit while still counting toward lap coverage, so the
    # round has to fail visibly and get skipped
    session = _session(race_control=[])

    with pytest.raises(openf1_source.RaceControlMissing):
        openf1_source.track_status_frame(session, 2026, 1)
