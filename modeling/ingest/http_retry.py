from __future__ import annotations

import requests

INITIAL_BACKOFF_SECONDS = 2
MAX_BACKOFF_SECONDS = 30


def retry_delay_seconds(response: requests.Response, attempt: int) -> float:
    """How long to wait before retrying, honouring Retry-After when sent."""
    retry_after = response.headers.get("Retry-After")
    if retry_after is not None:
        try:
            return float(retry_after)
        except ValueError:
            pass
    return min(INITIAL_BACKOFF_SECONDS * (2**attempt), MAX_BACKOFF_SECONDS)
