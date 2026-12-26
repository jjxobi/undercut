from __future__ import annotations

import os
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

# livetiming.formula1.com answers 401 to every unauthenticated request, so
# fastf1 >= 3.9 signs in to an F1 account and sends the F1TV subscription
# token. the credentials come from these two environment variables.
USERNAME_ENV = "F1_USERNAME"
PASSWORD_ENV = "F1_PASSWORD"


class LivetimingAuthError(RuntimeError):
    """No way to sign in to the F1 account that livetiming data now needs."""


def _stored_livetiming_token():
    """The token a previous sign-in left on disk, or None. Never signs in."""
    try:
        from fastf1.internals.f1account import token_manager
    except ImportError:
        return None
    try:
        return token_manager.get_stored()
    except Exception:  # noqa: BLE001 - a token we cannot read is a token we do not have
        return None


def check_livetiming_auth() -> None:
    """Fail now if there is no F1 sign-in, rather than one round at a time.

    fastf1 logs a failed sign-in as a warning and carries on unauthenticated,
    at which point every request comes back 401 and every session reports
    "No data for this session!". That is indistinguishable from a rate limit
    or an outage, so a run with no credentials otherwise looks like a
    transient failure and gets retried for hours.
    """
    if os.environ.get(USERNAME_ENV) and os.environ.get(PASSWORD_ENV):
        return

    token = _stored_livetiming_token()
    if token is not None and token.is_valid():
        return

    raise LivetimingAuthError(
        "no F1 account sign-in available, so livetiming.formula1.com will refuse every "
        f"request (401) and every session will look empty. Set {USERNAME_ENV} and "
        f"{PASSWORD_ENV} to an account with an active F1TV Access subscription, which "
        "fastf1 has required for timing data since v3.9."
    )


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
