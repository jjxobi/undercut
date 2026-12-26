import pandas as pd
import pytest

from modeling import config
from modeling.ingest import fastf1_source
from scripts import fetch_data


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
    def fake_build(seasons, refresh=False):
        return {
            "laps": pd.DataFrame({"Season": [2026] * 10, "Round": list(range(1, 11))}),
            "results": pd.DataFrame({"Season": [2026] * 10, "Round": list(range(1, 11))}),
        }

    merge_calls = []
    monkeypatch.setattr(fetch_data.build_dataset, "build", fake_build)
    monkeypatch.setattr(
        fetch_data.build_dataset, "merge_and_write_tables",
        lambda tables, seasons, out_dir: merge_calls.append(seasons),
    )

    fetch_data.fetch(processed_dir=tmp_path, seasons=[2026])

    assert merge_calls == [[2026]]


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
