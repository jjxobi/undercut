from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests

from modeling.ingest.http_retry import retry_delay_seconds

BASE_URL = "https://api.openf1.org/v1"
CACHE_DIR = Path("data/raw/openf1_cache")

# openf1 publishes the same timing feed formula 1 now charges for, going
# back to 2023. the free tier allows 30 requests a minute, and a season
# refresh makes about seven per race, so every request waits its turn.
FIRST_SEASON = 2023
MIN_REQUEST_INTERVAL_SECONDS = 2.1
MAX_RETRIES = 5

_last_request_at = 0.0


def _throttle() -> None:
    global _last_request_at
    wait = MIN_REQUEST_INTERVAL_SECONDS - (time.monotonic() - _last_request_at)
    if wait > 0:
        time.sleep(wait)
    _last_request_at = time.monotonic()


def _get_json(path: str, cache_key: str, refresh: bool = False) -> list[dict]:
    cache_file = CACHE_DIR / f"{cache_key}.json"
    if cache_file.exists() and not refresh:
        return json.loads(cache_file.read_text())

    url = f"{BASE_URL}/{path}"
    for attempt in range(MAX_RETRIES + 1):
        _throttle()
        response = requests.get(url, timeout=30)
        if response.status_code == 429 and attempt < MAX_RETRIES:
            time.sleep(retry_delay_seconds(response, attempt))
            continue
        response.raise_for_status()
        break

    payload = response.json()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(payload))
    return payload


SESSION_FEEDS = ("laps", "stints", "pit", "weather", "race_control", "position", "drivers")


class SessionNotFound(RuntimeError):
    """No openf1 race session falls on the round's date."""


@dataclass
class RaceSession:
    session_key: int
    date_start: pd.Timestamp
    laps: list[dict]
    stints: list[dict]
    pit: list[dict]
    weather: list[dict]
    race_control: list[dict]
    position: list[dict]
    drivers: list[dict]


def load_race_session(
    season: int, round_number: int, race_date: str, refresh: bool = False
) -> RaceSession:
    """Fetch every feed for one race, keyed off the round's date."""
    if season < FIRST_SEASON:
        raise ValueError(
            f"openf1 has no data before {FIRST_SEASON}, so season {season} cannot be "
            "fetched from it"
        )

    sessions = _get_json(
        f"sessions?year={season}&session_name=Race", f"sessions_{season}", refresh=refresh
    )
    wanted = pd.Timestamp(race_date).date()
    matching = [s for s in sessions if pd.Timestamp(s["date_start"]).date() == wanted]
    if not matching:
        raise SessionNotFound(
            f"no openf1 race session on {race_date} for {season} round {round_number}"
        )

    session_key = int(matching[0]["session_key"])
    feeds = {
        feed: _get_json(
            f"{feed}?session_key={session_key}", f"{feed}_{session_key}", refresh=refresh
        )
        for feed in SESSION_FEEDS
    }
    return RaceSession(
        session_key=session_key,
        date_start=pd.Timestamp(matching[0]["date_start"]),
        **feeds,
    )
