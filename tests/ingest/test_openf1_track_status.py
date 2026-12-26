import pandas as pd

from modeling.ingest import openf1_track_status

START = pd.Timestamp("2026-03-08T04:00:00+00:00")


def _message(offset_seconds, category, message, flag=None, scope=None, sector=None):
    return {
        "date": (START + pd.Timedelta(seconds=offset_seconds)).isoformat(),
        "category": category,
        "message": message,
        "flag": flag,
        "scope": scope,
        "sector": sector,
    }


def _timeline(messages):
    return openf1_track_status.status_timeline(messages, START)


def test_session_start_opens_on_green():
    timeline = _timeline([_message(0, "SessionStatus", "SESSION STARTED")])

    assert list(timeline["Status"]) == ["1"]
    assert list(timeline["Time"]) == [pd.Timedelta(0)]


def test_safety_car_holds_until_the_track_is_clear():
    # "SAFETY CAR IN THIS LAP" announces the car coming in, it does not mean
    # the track is green again, so the status has to hold until the clear
    timeline = _timeline([
        _message(0, "SessionStatus", "SESSION STARTED"),
        _message(60, "SafetyCar", "SAFETY CAR DEPLOYED"),
        _message(120, "SafetyCar", "SAFETY CAR IN THIS LAP"),
        _message(180, "Flag", "TRACK CLEAR", flag="CLEAR", scope="Track"),
    ])

    assert list(timeline["Status"]) == ["1", "4", "1"]
    assert list(timeline["Time"]) == [
        pd.Timedelta(0), pd.Timedelta(seconds=60), pd.Timedelta(seconds=180)
    ]


def test_virtual_safety_car_passes_through_ending_before_green():
    timeline = _timeline([
        _message(0, "SessionStatus", "SESSION STARTED"),
        _message(60, "SafetyCar", "VSC DEPLOYED"),
        _message(120, "SafetyCar", "VSC ENDING"),
        _message(180, "Flag", "TRACK CLEAR", flag="CLEAR", scope="Track"),
    ])

    assert list(timeline["Status"]) == ["1", "6", "7", "1"]


def test_session_aborted_is_a_red_flag():
    # no red flag is ever published as a track flag; a stoppage arrives as
    # SESSION ABORTED and the restart as SESSION STARTED
    timeline = _timeline([
        _message(0, "SessionStatus", "SESSION STARTED"),
        _message(60, "SessionStatus", "SESSION ABORTED"),
        _message(600, "SessionStatus", "SESSION STARTED"),
    ])

    assert list(timeline["Status"]) == ["1", "5", "1"]


def test_sector_flags_do_not_change_the_status():
    # fastf1's code 2 is a track-wide yellow from its own status feed, not a
    # composition of sector flags. checked against the committed 2026 round 1
    # data: folding sector yellows in agreed with fastf1 on 90.4% of laps and
    # reported 877 green laps against its 879, while ignoring them agreed on
    # 97.6% and reproduced the green count exactly
    timeline = _timeline([
        _message(0, "SessionStatus", "SESSION STARTED"),
        _message(60, "Flag", "YELLOW IN TRACK SECTOR 3", flag="YELLOW", scope="Sector", sector=3),
        _message(70, "Flag", "DOUBLE YELLOW IN TRACK SECTOR 5", flag="DOUBLE YELLOW",
                 scope="Sector", sector=5),
        _message(120, "Flag", "CLEAR IN TRACK SECTOR 3", flag="CLEAR", scope="Sector", sector=3),
    ])

    assert list(timeline["Status"]) == ["1"]


def test_driver_scope_flags_are_ignored():
    # blue flags are the single most common message and say nothing about
    # the state of the track
    timeline = _timeline([
        _message(0, "SessionStatus", "SESSION STARTED"),
        _message(60, "Flag", "WAVED BLUE FLAG FOR CAR 5", flag="BLUE", scope="Driver"),
    ])

    assert list(timeline["Status"]) == ["1"]


def test_chequered_flag_does_not_change_the_status():
    timeline = _timeline([
        _message(0, "SessionStatus", "SESSION STARTED"),
        _message(60, "Flag", "CHEQUERED FLAG", flag="CHEQUERED", scope="Track"),
    ])

    assert list(timeline["Status"]) == ["1"]


def test_messages_before_the_session_starts_are_ignored():
    # the pit exit opens well before the race does, and a status row from
    # then would put a green row at a negative race time
    timeline = _timeline([
        _message(-600, "Flag", "GREEN LIGHT - PIT EXIT OPEN", flag="GREEN", scope="Track"),
        _message(0, "SessionStatus", "SESSION STARTED"),
    ])

    assert list(timeline["Time"]) == [pd.Timedelta(0)]


def test_empty_race_control_gives_an_empty_timeline():
    timeline = _timeline([])

    assert list(timeline.columns) == ["Time", "Status"]
    assert len(timeline) == 0


def test_codes_for_window_collects_every_state_the_lap_ran_under():
    timeline = _timeline([
        _message(0, "SessionStatus", "SESSION STARTED"),
        _message(90, "SafetyCar", "VSC DEPLOYED"),
        _message(150, "SafetyCar", "VSC ENDING"),
    ])

    clean = openf1_track_status.codes_for_window(
        timeline, pd.Timedelta(seconds=0), pd.Timedelta(seconds=80)
    )
    mixed = openf1_track_status.codes_for_window(
        timeline, pd.Timedelta(seconds=80), pd.Timedelta(seconds=160)
    )

    assert clean == "1"
    assert mixed == "167"


def test_codes_for_window_is_empty_without_a_timeline():
    timeline = _timeline([])

    assert openf1_track_status.codes_for_window(
        timeline, pd.Timedelta(seconds=0), pd.Timedelta(seconds=90)
    ) == ""
