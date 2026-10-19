import pandas as pd
import pytest

from scripts import fit_models


def _fake_report(mean_actual_regret: float, mean_policy_regret: float, n_rows: int = 4) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "actual_regret_seconds": [mean_actual_regret] * n_rows,
            "policy_regret_seconds": [mean_policy_regret] * n_rows,
        }
    )


def _stub_models(monkeypatch, report: pd.DataFrame):
    calls = []
    monkeypatch.setattr(fit_models.fit_degradation_model, "run", lambda d: pd.DataFrame({"a": [1]}))
    monkeypatch.setattr(fit_models.fit_hazard_model, "run", lambda d: pd.DataFrame({"a": [1]}))
    monkeypatch.setattr(fit_models.fit_field_interaction_model, "run", lambda d: pd.DataFrame({"a": [1]}))
    monkeypatch.setattr(fit_models.run_evaluation, "run", lambda d: report)
    monkeypatch.setattr(fit_models.warm_cache, "build", lambda d: calls.append("warm_build") or {})
    monkeypatch.setattr(fit_models.warm_cache, "write", lambda warm, d: calls.append("warm_write"))
    return calls


def test_fit_runs_every_stage_and_writes_outputs(tmp_path, monkeypatch):
    calls = _stub_models(monkeypatch, _fake_report(100.0, 10.0))

    fit_models.fit(processed_dir=tmp_path)

    assert calls == ["warm_build", "warm_write"]
    for filename in [
        "degradation_coefficients.csv", "hazard_coefficients.csv",
        "field_interaction_coefficients.csv", "regret_report.csv", "evaluation_history.csv",
    ]:
        assert (tmp_path / filename).exists()


def test_fit_records_one_history_row_per_run(tmp_path, monkeypatch):
    _stub_models(monkeypatch, _fake_report(100.0, 10.0))

    fit_models.fit(processed_dir=tmp_path)

    history = pd.read_csv(tmp_path / fit_models.EVALUATION_HISTORY_FILENAME)
    assert len(history) == 1
    assert history.iloc[0]["mean_actual_regret_seconds"] == 100.0
    assert history.iloc[0]["mean_policy_regret_seconds"] == 10.0


def test_fit_skips_regression_check_without_enough_history(tmp_path, monkeypatch):
    # fewer than REGRESSION_HISTORY_WINDOW prior runs isn't enough to call
    # anything a trend, so a single bad-looking run must not block
    for mean_policy_regret in [10.0, 10.0]:
        _stub_models(monkeypatch, _fake_report(100.0, mean_policy_regret))
        fit_models.fit(processed_dir=tmp_path)

    _stub_models(monkeypatch, _fake_report(100.0, 1000.0))
    fit_models.fit(processed_dir=tmp_path)  # must not raise

    history = pd.read_csv(tmp_path / fit_models.EVALUATION_HISTORY_FILENAME)
    assert len(history) == 3


def test_fit_raises_when_regret_regresses_past_threshold(tmp_path, monkeypatch):
    for _ in range(fit_models.REGRESSION_HISTORY_WINDOW):
        _stub_models(monkeypatch, _fake_report(100.0, 10.0))
        fit_models.fit(processed_dir=tmp_path)

    _stub_models(monkeypatch, _fake_report(100.0, 10.0 * (1 + fit_models.REGRESSION_THRESHOLD_FRACTION) + 1))

    with pytest.raises(RuntimeError):
        fit_models.fit(processed_dir=tmp_path)

    # the regressed run must not have been recorded or allowed to warm the cache
    history = pd.read_csv(tmp_path / fit_models.EVALUATION_HISTORY_FILENAME)
    assert len(history) == fit_models.REGRESSION_HISTORY_WINDOW


def test_fit_proceeds_when_within_threshold(tmp_path, monkeypatch):
    for _ in range(fit_models.REGRESSION_HISTORY_WINDOW):
        _stub_models(monkeypatch, _fake_report(100.0, 10.0))
        fit_models.fit(processed_dir=tmp_path)

    calls = _stub_models(monkeypatch, _fake_report(100.0, 10.0 * (1 + fit_models.REGRESSION_THRESHOLD_FRACTION) - 1))
    fit_models.fit(processed_dir=tmp_path)

    assert calls == ["warm_build", "warm_write"]
    history = pd.read_csv(tmp_path / fit_models.EVALUATION_HISTORY_FILENAME)
    assert len(history) == fit_models.REGRESSION_HISTORY_WINDOW + 1
