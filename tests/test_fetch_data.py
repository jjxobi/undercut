import pandas as pd
import pytest

from modeling import config
from modeling.degradation import circuit_variants
from modeling.ingest import fastf1_source
from scripts import fetch_data


def _complete_laps_frame(rounds: list[int]) -> pd.DataFrame:
    data = {column: [1] * len(rounds) for column in fetch_data.REQUIRED_LAP_COLUMNS}
    data["Season"] = [2026] * len(rounds)
    data["Round"] = rounds
    return pd.DataFrame(data)


def test_fetch_calls_build_then_merge_and_write(tmp_path, monkeypatch):
    calls = []

    def fake_build(seasons, refresh=False):
        calls.append(("build", seasons, refresh))
        return {"laps": pd.DataFrame(), "results": pd.DataFrame()}

    def fake_merge_and_write_tables(tables, seasons, out_dir):
        calls.append(("write_tables", seasons, out_dir))

    monkeypatch.setattr(fetch_data.build_dataset, "build", fake_build)
    monkeypatch.setattr(fetch_data.build_dataset, "merge_and_write_tables", fake_merge_and_write_tables)

    fetch_data.fetch(processed_dir=tmp_path, seasons=[2024, 2025])

    assert calls == [
        ("build", [2024, 2025], True),
        ("write_tables", [2024, 2025], tmp_path),
    ]


def test_fetch_defaults_to_just_the_current_season(tmp_path, monkeypatch):
    # a monthly refresh must not re-pull the whole 2018-2026 history every
    # time -- past seasons never change, so only the current season needs
    # to be re-fetched and merged in
    calls = []

    monkeypatch.setattr(
        fetch_data.build_dataset, "build",
        lambda seasons, refresh=False: calls.append(seasons)
        or {"laps": pd.DataFrame(), "results": pd.DataFrame()},
    )
    monkeypatch.setattr(fetch_data.build_dataset, "merge_and_write_tables", lambda tables, seasons, out_dir: None)

    fetch_data.fetch(processed_dir=tmp_path)

    assert calls == [[config.LAST_CONFIRMED_SEASON]]


def test_fetch_refuses_to_merge_when_laps_are_mostly_missing(tmp_path, monkeypatch):
    # results (Jolpica) succeeding while laps (FastF1) come back almost empty
    # is the signature of a failed fetch, not a real absence of lap data --
    # this must never be allowed to silently overwrite good existing data
    merge_calls = []

    def fake_build(seasons, refresh=False):
        return {
            "laps": pd.DataFrame({"Season": [2026], "Round": [1]}),
            "results": pd.DataFrame({"Season": [2026] * 10, "Round": list(range(1, 11))}),
        }

    monkeypatch.setattr(fetch_data.build_dataset, "build", fake_build)
    monkeypatch.setattr(
        fetch_data.build_dataset, "merge_and_write_tables",
        lambda tables, seasons, out_dir: merge_calls.append(seasons),
    )

    with pytest.raises(RuntimeError):
        fetch_data.fetch(processed_dir=tmp_path, seasons=[2026])

    assert merge_calls == []


def test_fetch_proceeds_when_laps_coverage_is_healthy(tmp_path, monkeypatch):
    rounds = list(range(1, 11))

    def fake_build(seasons, refresh=False):
        return {
            "laps": _complete_laps_frame(rounds),
            "results": pd.DataFrame({"Season": [2026] * 10, "Round": rounds}),
        }

    merge_calls = []
    monkeypatch.setattr(fetch_data.build_dataset, "build", fake_build)
    monkeypatch.setattr(
        fetch_data.build_dataset, "merge_and_write_tables",
        lambda tables, seasons, out_dir: merge_calls.append(seasons),
    )

    fetch_data.fetch(processed_dir=tmp_path, seasons=[2026])

    assert merge_calls == [[2026]]


def test_fetch_refuses_to_merge_when_a_sector_time_column_is_missing(tmp_path, monkeypatch):
    # the openf1 laps frame once carried every row but omitted the sector time
    # columns entirely -- the row-count coverage check alone can't catch that
    rounds = list(range(1, 11))
    laps = _complete_laps_frame(rounds).drop(columns=["Sector2Time"])
    merge_calls = []

    monkeypatch.setattr(
        fetch_data.build_dataset, "build",
        lambda seasons, refresh=False: {
            "laps": laps,
            "results": pd.DataFrame({"Season": [2026] * 10, "Round": rounds}),
        },
    )
    monkeypatch.setattr(
        fetch_data.build_dataset, "merge_and_write_tables",
        lambda tables, seasons, out_dir: merge_calls.append(seasons),
    )

    with pytest.raises(RuntimeError, match="Sector2Time"):
        fetch_data.fetch(processed_dir=tmp_path, seasons=[2026])

    assert merge_calls == []


def test_fetch_refuses_to_merge_when_another_required_column_is_missing(tmp_path, monkeypatch):
    rounds = list(range(1, 11))
    laps = _complete_laps_frame(rounds).drop(columns=["PitInTime"])
    merge_calls = []

    monkeypatch.setattr(
        fetch_data.build_dataset, "build",
        lambda seasons, refresh=False: {
            "laps": laps,
            "results": pd.DataFrame({"Season": [2026] * 10, "Round": rounds}),
        },
    )
    monkeypatch.setattr(
        fetch_data.build_dataset, "merge_and_write_tables",
        lambda tables, seasons, out_dir: merge_calls.append(seasons),
    )

    with pytest.raises(RuntimeError, match="PitInTime"):
        fetch_data.fetch(processed_dir=tmp_path, seasons=[2026])

    assert merge_calls == []


def test_fetch_proceeds_when_laps_frame_has_every_required_column(tmp_path, monkeypatch):
    rounds = list(range(1, 11))
    laps = _complete_laps_frame(rounds)
    merge_calls = []

    monkeypatch.setattr(
        fetch_data.build_dataset, "build",
        lambda seasons, refresh=False: {
            "laps": laps,
            "results": pd.DataFrame({"Season": [2026] * 10, "Round": rounds}),
        },
    )
    monkeypatch.setattr(
        fetch_data.build_dataset, "merge_and_write_tables",
        lambda tables, seasons, out_dir: merge_calls.append(seasons),
    )

    fetch_data.fetch(processed_dir=tmp_path, seasons=[2026])

    assert merge_calls == [[2026]]


def test_required_lap_columns_includes_every_sector_time_column():
    assert set(circuit_variants.SECTOR_TIME_COLUMNS) <= set(fetch_data.REQUIRED_LAP_COLUMNS)


def test_main_reports_a_missing_f1_sign_in_as_a_configuration_error(monkeypatch, capsys):
    # a credential problem is not transient, so the workflow must be able to
    # tell it apart from a failed fetch and stop retrying immediately
    def fake_fetch(processed_dir, seasons):
        raise fastf1_source.LivetimingAuthError("no credentials")

    monkeypatch.setattr(fetch_data, "fetch", fake_fetch)
    monkeypatch.setattr("sys.argv", ["fetch_data.py"])

    with pytest.raises(SystemExit) as exit_info:
        fetch_data.main()

    assert exit_info.value.code == fetch_data.CONFIG_ERROR_EXIT_CODE
    assert "no credentials" in capsys.readouterr().err
