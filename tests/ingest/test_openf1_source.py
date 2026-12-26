import json

import pandas as pd
import pytest
import requests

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
