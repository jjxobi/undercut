from __future__ import annotations

import time
from pathlib import Path

import fastf1
import pandas as pd
import requests
from fastf1.exceptions import RateLimitExceededError

CACHE_DIR = Path("data/raw/fastf1_cache")
RATE_LIMIT_BACKOFF_SECONDS = 65 * 60
MAX_RATE_LIMIT_RETRIES = 3
# a connection error/timeout from a CI runner is usually a transient block,
# not a permanent outage -- worth a few short retries before giving up,
# separately from the much longer rate-limit backoff above
NETWORK_RETRY_BACKOFF_SECONDS = 30
MAX_NETWORK_RETRIES = 3


def enable_cache(cache_dir: Path = CACHE_DIR) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))
    # fastf1 normally catches any failure inside an individual data loader
    # (session info, timing data, weather, ...) and downgrades it to a
    # logged warning, leaving that data simply unloaded instead of raising --
    # which was hiding a real, retryable failure from load_race_session
    # below. this turns that off so a genuine failure actually raises.
    fastf1.logger.LoggingManager.debug = True


def load_race_session(season: int, round_number: int):
    rate_limit_attempt = 0
    network_attempt = 0
    while True:
        try:
            session = fastf1.get_session(season, round_number, "R")
            session.load(laps=True, weather=True, telemetry=False, messages=False)
            return session
        except RateLimitExceededError:
            rate_limit_attempt += 1
            if rate_limit_attempt >= MAX_RATE_LIMIT_RETRIES:
                raise
            time.sleep(RATE_LIMIT_BACKOFF_SECONDS)
        except requests.exceptions.RequestException:
            network_attempt += 1
            if network_attempt >= MAX_NETWORK_RETRIES:
                raise
            time.sleep(NETWORK_RETRY_BACKOFF_SECONDS)


def laps_frame(session, season: int, round_number: int) -> pd.DataFrame:
    laps = session.laps.copy()
    laps.insert(0, "Season", season)
    laps.insert(1, "Round", round_number)
    return laps


def track_status_frame(session, season: int, round_number: int) -> pd.DataFrame:
    status = session.track_status.copy()
    status.insert(0, "Season", season)
    status.insert(1, "Round", round_number)
    return status


def weather_frame(session, season: int, round_number: int) -> pd.DataFrame:
    weather = session.weather_data.copy()
    weather.insert(0, "Season", season)
    weather.insert(1, "Round", round_number)
    return weather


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
