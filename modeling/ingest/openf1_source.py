from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests

from modeling.ingest import openf1_track_status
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


def prepare() -> None:
    """Nothing to set up; the cache directory is created on first write."""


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


LAP_COLUMNS = [
    "Season", "Round", "Driver", "LapNumber", "LapTime",
    "Sector1Time", "Sector2Time", "Sector3Time",
    "LapStartTime", "Time",
    "Stint", "Compound", "TyreLife", "PitInTime", "PitOutTime", "Position",
    "TrackStatus", "IsAccurate",
]


def _seconds_to_timedelta(values) -> pd.Series:
    return pd.to_timedelta(pd.to_numeric(values, errors="coerce"), unit="s")


def laps_frame(session: RaceSession, season: int, round_number: int) -> pd.DataFrame:
    laps = pd.DataFrame(session.laps)
    if laps.empty:
        return pd.DataFrame()

    acronyms = {
        int(d["driver_number"]): d["name_acronym"]
        for d in session.drivers
        if d.get("name_acronym")
    }
    laps["Driver"] = laps["driver_number"].map(acronyms)
    laps = laps.dropna(subset=["Driver"]).copy()
    if laps.empty:
        return pd.DataFrame()

    laps["Season"] = season
    laps["Round"] = round_number
    laps["LapNumber"] = laps["lap_number"].astype(int)
    laps["LapTime"] = _seconds_to_timedelta(laps["lap_duration"])
    laps["Sector1Time"] = _seconds_to_timedelta(laps["duration_sector_1"])
    laps["Sector2Time"] = _seconds_to_timedelta(laps["duration_sector_2"])
    laps["Sector3Time"] = _seconds_to_timedelta(laps["duration_sector_3"])
    # openf1 mixes timestamps with and without fractional seconds in the same
    # feed, which makes pandas infer a format from the first row and then
    # raise partway through a real race, so the format is pinned explicitly.
    laps["LapStartTime"] = (
        pd.to_datetime(laps["date_start"], utc=True, format="ISO8601") - session.date_start
    )
    laps["Time"] = laps["LapStartTime"] + laps["LapTime"]

    laps = _add_stint_columns(laps, session.stints)
    laps = _add_pit_columns(laps, session.pit, session.date_start)
    laps = _add_position(laps, session.position, session.date_start)
    laps = _add_track_status(laps, session.race_control, session.date_start)
    laps = _add_is_accurate(laps)
    laps = _fix_dtypes(laps)

    return laps[LAP_COLUMNS].sort_values(["Driver", "LapNumber"]).reset_index(drop=True)


def _fix_dtypes(laps: pd.DataFrame) -> pd.DataFrame:
    """Pin dtypes to match the committed fastf1 data, not just the values.

    _add_stint_columns seeds Stint and TyreLife with pd.NA, which leaves them
    object dtype even once every entry is numeric. merge_and_write_tables
    concatenates onto data/processed/laps.parquet, where those columns are
    float64, and one object column promotes the whole merged column back to
    object for every season already on disk.

    the degradation model's patsy formula reads TyreLife as a continuous
    regressor: "CorrectedLapTimeSeconds ~ TyreLife + TyreLifeSquared + ...".
    object dtype makes patsy treat it as categorical instead, one dummy per
    distinct tyre age, which drops the quadratic wear term and breaks the
    fe_params lookup that expects a single "TyreLife" coefficient.
    """
    laps["Stint"] = pd.to_numeric(laps["Stint"], errors="coerce").astype("float64")
    laps["TyreLife"] = pd.to_numeric(laps["TyreLife"], errors="coerce").astype("float64")
    laps["Compound"] = laps["Compound"].astype(object)
    laps["TrackStatus"] = laps["TrackStatus"].astype(object)
    return laps


def _add_stint_columns(laps: pd.DataFrame, stints: list[dict]) -> pd.DataFrame:
    """Assign stint, compound and tyre age, realigned to fastf1's boundaries.

    openf1's lap_start is the in-lap of the stop that created the stint. that
    lap was driven on the old tyre, and fastf1 keeps it with the previous
    stint, opening the new one on the out-lap. taking openf1's ranges as they
    come puts the new compound on the in-lap and restarts tyre age a lap
    early, which hands the degradation model a lap it reads as fresh-tyre when
    it was actually run on worn rubber.

    checked against the committed 2026 round 1 laps, all 1006 of them: with
    this realignment, stint number, compound and tyre age each agree with the
    fastf1 data exactly. without it, tyre age was right on 27% of laps.
    """
    laps["Stint"] = pd.NA
    laps["Compound"] = pd.NA
    laps["TyreLife"] = pd.NA

    by_driver: dict = {}
    for stint in stints:
        by_driver.setdefault(stint["driver_number"], []).append(stint)

    for driver_number, driver_stints in by_driver.items():
        driver_stints = sorted(driver_stints, key=lambda s: s["stint_number"])
        driver_laps = laps["driver_number"] == driver_number
        if not driver_laps.any():
            continue
        final_lap = int(laps.loc[driver_laps, "LapNumber"].max())

        for index, stint in enumerate(driver_stints):
            start = 1 if index == 0 else int(stint["lap_start"]) + 1
            is_last = index + 1 == len(driver_stints)
            end = final_lap if is_last else int(driver_stints[index + 1]["lap_start"])
            if start > end:
                continue

            in_stint = driver_laps & laps["LapNumber"].between(start, end)
            laps.loc[in_stint, "Stint"] = stint["stint_number"]
            laps.loc[in_stint, "Compound"] = stint["compound"]
            # tyre_age_at_start counts laps already on the tyre, and fastf1
            # counts the current lap, so a fresh tyre's first lap is 1
            laps.loc[in_stint, "TyreLife"] = (
                (stint["tyre_age_at_start"] or 0)
                + (laps.loc[in_stint, "LapNumber"] - start)
                + 1
            )
    return laps


def _add_pit_columns(laps: pd.DataFrame, pit: list[dict], session_start) -> pd.DataFrame:
    laps["PitInTime"] = pd.Series(pd.NaT, index=laps.index, dtype="timedelta64[ns]")
    laps["PitOutTime"] = pd.Series(pd.NaT, index=laps.index, dtype="timedelta64[ns]")
    for stop in pit:
        entered = pd.Timestamp(stop["date"]) - session_start
        same_driver = laps["driver_number"] == stop["driver_number"]
        laps.loc[same_driver & (laps["LapNumber"] == stop["lap_number"]), "PitInTime"] = entered
        laps.loc[
            same_driver & (laps["LapNumber"] == stop["lap_number"] + 1), "PitOutTime"
        ] = entered + pd.Timedelta(seconds=stop.get("pit_duration") or 0)
    return laps


def _add_position(laps: pd.DataFrame, position: list[dict], session_start) -> pd.DataFrame:
    if not position:
        laps["Position"] = pd.NA
        return laps

    updates = pd.DataFrame(position)
    updates["Time"] = (
        pd.to_datetime(updates["date"], utc=True, format="ISO8601") - session_start
    )
    updates = updates.sort_values("Time")

    # a null date_start upstream makes Time NaT, and merge_asof raises if its
    # join key contains one, so those rows sit out the merge and come back
    # afterwards with no position rather than taking down the whole join.
    has_time = laps["Time"].notna()
    timed = laps[has_time]
    untimed = laps[~has_time].copy()
    untimed["Position"] = pd.NA

    merged = pd.merge_asof(
        timed.sort_values("Time"),
        updates[["Time", "driver_number", "position"]],
        on="Time",
        by="driver_number",
        direction="backward",
    )
    merged["Position"] = merged["position"]
    merged = merged.drop(columns=["position"])

    return pd.concat([merged, untimed], ignore_index=True)


def _add_track_status(laps: pd.DataFrame, race_control: list[dict], session_start) -> pd.DataFrame:
    timeline = openf1_track_status.status_timeline(race_control, session_start)
    laps["TrackStatus"] = [
        openf1_track_status.codes_for_window(timeline, start, end)
        for start, end in zip(laps["LapStartTime"], laps["Time"], strict=True)
    ]
    return laps


def _add_is_accurate(laps: pd.DataFrame) -> pd.DataFrame:
    """Rebuild fastf1's IsAccurate from the parts openf1 gives.

    fastf1 means by it that the lap's start and end are known and the time is
    not distorted by a pit stop or missing data. that maps onto: a lap time,
    all three sector times, neither an in-lap nor an out-lap, and not the
    standing-start first lap, whose start time is not a flying lap start.

    checked against the committed 2026 round 1 laps. this column alone agrees
    with fastf1 on 90% of laps, because fastf1 also drops most laps run under
    a virtual safety car. that gap does not reach the models: accurate_laps
    requires green track status as well, which removes those same laps. on the
    composite filter, the one that decides what the degradation model is fitted
    on, the two sources agree on 99.0%, 836 laps against 834.

    there is deliberately no tolerance on the sector sum. across every lap
    fastf1 called accurate, openf1's lap_duration equalled its sector sum
    exactly, so a magnitude threshold would be a constant invented to guard a
    case the feed does not produce. a missing sector still fails the notna
    check below.
    """
    sector_sum = sum(
        _seconds_to_timedelta(laps[f"duration_sector_{n}"]).dt.total_seconds()
        for n in (1, 2, 3)
    )

    laps["IsAccurate"] = (
        laps["LapTime"].dt.total_seconds().notna()
        & sector_sum.notna()
        & ~laps["is_pit_out_lap"].fillna(False).astype(bool)
        & laps["PitInTime"].isna()
        & (laps["LapNumber"] > 1)
    )
    return laps


WEATHER_COLUMNS = {
    "air_temperature": "AirTemp",
    "track_temperature": "TrackTemp",
    "rainfall": "Rainfall",
    "humidity": "Humidity",
    "pressure": "Pressure",
    "wind_speed": "WindSpeed",
    "wind_direction": "WindDirection",
}


class RaceControlMissing(RuntimeError):
    """The race control feed is empty, so track status cannot be rebuilt."""


def weather_frame(session: RaceSession, season: int, round_number: int) -> pd.DataFrame:
    weather = pd.DataFrame(session.weather)
    if weather.empty:
        return pd.DataFrame()

    # openf1 mixes timestamps with and without fractional seconds in the same
    # feed, which makes pandas infer a format from the first row and then
    # raise partway through a real race, so the format is pinned explicitly.
    weather["Time"] = (
        pd.to_datetime(weather["date"], utc=True, format="ISO8601") - session.date_start
    )
    weather = weather.rename(columns=WEATHER_COLUMNS)
    weather.insert(0, "Season", season)
    weather.insert(1, "Round", round_number)
    return weather[["Season", "Round", "Time", *WEATHER_COLUMNS.values()]]


def track_status_frame(session: RaceSession, season: int, round_number: int) -> pd.DataFrame:
    timeline = openf1_track_status.status_timeline(session.race_control, session.date_start)
    if len(timeline) == 0:
        raise RaceControlMissing(
            f"no race control messages for {season} round {round_number}, so track "
            "status cannot be rebuilt and the round has to be skipped"
        )

    timeline.insert(0, "Season", season)
    timeline.insert(1, "Round", round_number)
    return timeline[["Season", "Round", "Time", "Status"]]
