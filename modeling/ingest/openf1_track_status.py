from __future__ import annotations

import pandas as pd

# fastf1 publishes one status code per lap. openf1 publishes the race control
# messages those codes are derived from, so the codes get replayed out of
# them. across the whole 2026 season the vocabulary below is the complete set.
#
# sector flags are deliberately ignored. fastf1's code 2 is a track-wide
# yellow from its own status feed, not something built up out of sector
# flags, so folding those in reports a yellow where fastf1 reports none.
GREEN = "1"
SAFETY_CAR = "4"
RED = "5"
VIRTUAL_SAFETY_CAR = "6"
VIRTUAL_SAFETY_CAR_ENDING = "7"

CLEARING_FLAGS = {"CLEAR", "GREEN"}


def status_timeline(race_control: list[dict], session_start: pd.Timestamp) -> pd.DataFrame:
    """Replay race control into (Time, Status) rows, one per transition."""
    rows: list[dict] = []
    global_state = GREEN
    started = False

    for message in sorted(race_control, key=lambda m: m["date"]):
        category = message.get("category")
        text = (message.get("message") or "").upper()
        flag = message.get("flag")
        scope = message.get("scope")

        if category == "SessionStatus":
            if "ABORTED" in text:
                global_state = RED
            elif "STARTED" in text:
                global_state = GREEN
                started = True
            else:
                continue
        elif category == "SafetyCar":
            if "VSC DEPLOYED" in text:
                global_state = VIRTUAL_SAFETY_CAR
            elif "VSC ENDING" in text:
                global_state = VIRTUAL_SAFETY_CAR_ENDING
            elif "SAFETY CAR DEPLOYED" in text:
                global_state = SAFETY_CAR
            else:
                # "SAFETY CAR IN THIS LAP" announces the car coming in; the
                # track is not green until the clear arrives
                continue
        elif category == "Flag" and scope == "Track" and flag in CLEARING_FLAGS:
            global_state = GREEN
        else:
            continue

        if not started:
            continue

        status = global_state
        if rows and rows[-1]["Status"] == status:
            continue
        rows.append({
            "Time": pd.Timestamp(message["date"]) - session_start,
            "Status": status,
        })

    return pd.DataFrame(rows, columns=["Time", "Status"])


def codes_for_window(timeline: pd.DataFrame, start, end) -> str:
    """Every distinct code in force during [start, end], in first-seen order."""
    if len(timeline) == 0:
        return ""

    before = timeline[timeline["Time"] <= start]
    during = timeline[(timeline["Time"] > start) & (timeline["Time"] <= end)]
    statuses = list(before.tail(1)["Status"]) + list(during["Status"])

    seen: list[str] = []
    for status in statuses:
        for code in status:
            if code not in seen:
                seen.append(code)
    return "".join(seen)
