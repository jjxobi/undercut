from pathlib import Path

from scripts import refresh


def test_refresh_fetches_then_fits_in_order(tmp_path, monkeypatch):
    calls = []

    monkeypatch.setattr(
        refresh.fetch_data, "fetch",
        lambda processed_dir, seasons: calls.append(("fetch", processed_dir, seasons)),
    )
    monkeypatch.setattr(refresh.fit_models, "fit", lambda processed_dir: calls.append(("fit", processed_dir)))

    refresh.refresh(processed_dir=tmp_path, seasons=[2024, 2025])

    assert calls == [("fetch", tmp_path, [2024, 2025]), ("fit", tmp_path)]


def test_refresh_defaults_to_the_module_level_processed_dir(monkeypatch):
    calls = []

    monkeypatch.setattr(
        refresh.fetch_data, "fetch",
        lambda processed_dir, seasons: calls.append(("fetch", processed_dir, seasons)),
    )
    monkeypatch.setattr(refresh.fit_models, "fit", lambda processed_dir: calls.append(("fit", processed_dir)))

    refresh.refresh()

    assert calls == [("fetch", Path("data/processed"), None), ("fit", Path("data/processed"))]
