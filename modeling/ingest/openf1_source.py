from __future__ import annotations

import json
import time
from pathlib import Path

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
