from types import SimpleNamespace

import pandas as pd
import pytest

from modeling.ingest import fastf1_source


class _FakeSession:
    def __init__(self, laps, track_status, weather_data):
        self.laps = laps
        self.track_status = track_status
        self.weather_data = weather_data
        self.load_calls: list[dict] = []

    def load(self, **kwargs):
        self.load_calls.append(kwargs)


def test_enable_cache_creates_dir_and_calls_fastf1(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        fastf1_source.fastf1.Cache, "enable_cache", lambda path: calls.append(path)
    )
    cache_dir = tmp_path / "fastf1_cache"

    fastf1_source.enable_cache(cache_dir)

    assert cache_dir.exists()
    assert calls == [str(cache_dir)]


def test_enable_cache_turns_off_fastf1s_catch_all_error_handling(tmp_path, monkeypatch):
    # fastf1 normally swallows any failure in an individual data loader
    # (a dropped connection, a blocked request) into a logged warning and
    # leaves that data simply unloaded, which hides the real error from
    # anything trying to retry on it. LoggingManager.debug = True disables
    # that so a real failure actually raises and can be retried on.
    monkeypatch.setattr(fastf1_source.fastf1.Cache, "enable_cache", lambda path: None)
    monkeypatch.setattr(fastf1_source.fastf1.logger.LoggingManager, "debug", False)

    fastf1_source.enable_cache(tmp_path / "fastf1_cache")

    assert fastf1_source.fastf1.logger.LoggingManager.debug is True


def test_load_race_session_calls_get_session_and_load(monkeypatch):
    fake_session = _FakeSession(pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    calls = []

    def fake_get_session(season, round_number, identifier):
        calls.append((season, round_number, identifier))
        return fake_session

    monkeypatch.setattr(fastf1_source.fastf1, "get_session", fake_get_session)

    result = fastf1_source.load_race_session(2023, 5)

    assert result is fake_session
    assert calls == [(2023, 5, "R")]
    assert fake_session.load_calls == [
        {"laps": True, "weather": True, "telemetry": False, "messages": False}
    ]


def test_load_race_session_retries_on_rate_limit_then_succeeds(monkeypatch):
    fake_session = _FakeSession(pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    calls = []
    sleep_calls = []

    def fake_get_session(season, round_number, identifier):
        calls.append((season, round_number, identifier))
        if len(calls) < 3:
            raise fastf1_source.RateLimitExceededError("any API: 500 calls/h")
        return fake_session

    monkeypatch.setattr(fastf1_source.fastf1, "get_session", fake_get_session)
    monkeypatch.setattr(fastf1_source.time, "sleep", lambda s: sleep_calls.append(s))

    result = fastf1_source.load_race_session(2023, 5)

    assert result is fake_session
    assert len(calls) == 3
    assert sleep_calls == [fastf1_source.RATE_LIMIT_BACKOFF_SECONDS] * 2


def test_load_race_session_raises_after_max_retries(monkeypatch):
    def fake_get_session(season, round_number, identifier):
        raise fastf1_source.RateLimitExceededError("any API: 500 calls/h")

    monkeypatch.setattr(fastf1_source.fastf1, "get_session", fake_get_session)
    sleep_calls = []
    monkeypatch.setattr(fastf1_source.time, "sleep", lambda s: sleep_calls.append(s))

    with pytest.raises(fastf1_source.RateLimitExceededError):
        fastf1_source.load_race_session(2023, 5)

    assert len(sleep_calls) == fastf1_source.MAX_RATE_LIMIT_RETRIES - 1


def test_load_race_session_retries_on_network_error_then_succeeds(monkeypatch):
    fake_session = _FakeSession(pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    calls = []
    sleep_calls = []

    def fake_get_session(season, round_number, identifier):
        calls.append((season, round_number, identifier))
        if len(calls) < 3:
            raise fastf1_source.requests.exceptions.ConnectionError("blocked")
        return fake_session

    monkeypatch.setattr(fastf1_source.fastf1, "get_session", fake_get_session)
    monkeypatch.setattr(fastf1_source.time, "sleep", lambda s: sleep_calls.append(s))

    result = fastf1_source.load_race_session(2023, 5)

    assert result is fake_session
    assert len(calls) == 3
    assert sleep_calls == [fastf1_source.NETWORK_RETRY_BACKOFF_SECONDS] * 2


def test_load_race_session_raises_after_max_network_retries(monkeypatch):
    def fake_get_session(season, round_number, identifier):
        raise fastf1_source.requests.exceptions.ConnectionError("blocked")

    monkeypatch.setattr(fastf1_source.fastf1, "get_session", fake_get_session)
    sleep_calls = []
    monkeypatch.setattr(fastf1_source.time, "sleep", lambda s: sleep_calls.append(s))

    with pytest.raises(fastf1_source.requests.exceptions.ConnectionError):
        fastf1_source.load_race_session(2023, 5)

    assert len(sleep_calls) == fastf1_source.MAX_NETWORK_RETRIES - 1


def test_load_race_session_does_not_retry_on_other_exceptions(monkeypatch):
    def fake_get_session(season, round_number, identifier):
        raise ValueError("some other failure")

    monkeypatch.setattr(fastf1_source.fastf1, "get_session", fake_get_session)
    sleep_calls = []
    monkeypatch.setattr(fastf1_source.time, "sleep", lambda s: sleep_calls.append(s))

    with pytest.raises(ValueError, match="some other failure"):
        fastf1_source.load_race_session(2023, 5)

    assert sleep_calls == []


def test_laps_frame_adds_season_and_round():
    laps = pd.DataFrame({"Driver": ["VER"], "LapNumber": [1]})
    session = SimpleNamespace(laps=laps)

    result = fastf1_source.laps_frame(session, 2023, 5)

    assert list(result.columns[:2]) == ["Season", "Round"]
    assert result.iloc[0]["Season"] == 2023
    assert result.iloc[0]["Round"] == 5


def test_track_status_frame_adds_season_and_round():
    status = pd.DataFrame({"Time": [pd.Timedelta(seconds=0)], "Status": ["1"]})
    session = SimpleNamespace(track_status=status)

    result = fastf1_source.track_status_frame(session, 2023, 5)

    assert result.iloc[0]["Season"] == 2023
    assert result.iloc[0]["Round"] == 5
    assert result.iloc[0]["Status"] == "1"


def test_weather_frame_adds_season_and_round():
    weather = pd.DataFrame({"Time": [pd.Timedelta(seconds=0)], "AirTemp": [22.0]})
    session = SimpleNamespace(weather_data=weather)

    result = fastf1_source.weather_frame(session, 2023, 5)

    assert result.iloc[0]["Season"] == 2023
    assert result.iloc[0]["Round"] == 5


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

    result = fastf1_source.stints_frame(laps)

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

    result = fastf1_source.pit_stops_frame(laps)

    assert len(result) == 1
    assert result.iloc[0]["LapNumber"] == 10
    assert result.iloc[0]["PitInTime"] == pd.Timedelta(seconds=100)
    assert result.iloc[0]["PitOutTime"] == pd.Timedelta(seconds=120)


def test_check_livetiming_auth_passes_with_credentials_in_the_environment(monkeypatch):
    monkeypatch.setenv("F1_USERNAME", "someone@example.com")
    monkeypatch.setenv("F1_PASSWORD", "hunter2")

    fastf1_source.check_livetiming_auth()


def test_check_livetiming_auth_passes_with_an_unexpired_stored_token(monkeypatch):
    # an interactive sign-in leaves a token on disk that is good for a few
    # days, so a local run needs no credentials in the environment
    monkeypatch.delenv("F1_USERNAME", raising=False)
    monkeypatch.delenv("F1_PASSWORD", raising=False)
    monkeypatch.setattr(
        fastf1_source, "_stored_livetiming_token", lambda: SimpleNamespace(is_valid=lambda: True)
    )

    fastf1_source.check_livetiming_auth()


def test_check_livetiming_auth_raises_without_credentials_or_a_token(monkeypatch):
    # livetiming.formula1.com answers 401 to every unauthenticated request,
    # and fastf1 only logs the sign-in failure as a warning before reporting
    # every session as having no data. without this check a missing
    # credential is indistinguishable from a rate limit or an outage
    monkeypatch.delenv("F1_USERNAME", raising=False)
    monkeypatch.delenv("F1_PASSWORD", raising=False)
    monkeypatch.setattr(fastf1_source, "_stored_livetiming_token", lambda: None)

    with pytest.raises(fastf1_source.LivetimingAuthError, match="F1_USERNAME"):
        fastf1_source.check_livetiming_auth()


def test_check_livetiming_auth_raises_when_the_stored_token_has_expired(monkeypatch):
    # an expired token cannot be renewed without credentials to sign in with
    monkeypatch.delenv("F1_USERNAME", raising=False)
    monkeypatch.delenv("F1_PASSWORD", raising=False)
    monkeypatch.setattr(
        fastf1_source, "_stored_livetiming_token", lambda: SimpleNamespace(is_valid=lambda: False)
    )

    with pytest.raises(fastf1_source.LivetimingAuthError):
        fastf1_source.check_livetiming_auth()


def test_check_livetiming_auth_only_needs_one_of_the_two_credentials_missing(monkeypatch):
    monkeypatch.setenv("F1_USERNAME", "someone@example.com")
    monkeypatch.delenv("F1_PASSWORD", raising=False)
    monkeypatch.setattr(fastf1_source, "_stored_livetiming_token", lambda: None)

    with pytest.raises(fastf1_source.LivetimingAuthError):
        fastf1_source.check_livetiming_auth()
