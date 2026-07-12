import json
from pathlib import Path

from glass_skull.experiment_store import prune_experiments
from glass_skull.ui_settings import (
    PERSISTED_UI_KEYS,
    apply_ui_settings,
    keep_ui_settings_alive,
    load_ui_settings,
    save_ui_settings_if_changed,
)


def test_ui_settings_round_trip_and_dirty_check(tmp_path) -> None:
    path = tmp_path / "ui_settings.json"
    state = {
        "direct_steering_targets": "L3-N7\nL4-N8",
        "direct_steering_strength": 12.5,
        "map_rank_layout": False,
        "experiments_max_gb": 5.0,
        "unrelated_key": "ignored",
    }
    assert save_ui_settings_if_changed(state, path) is True
    assert save_ui_settings_if_changed(state, path) is False  # unchanged -> no write
    state["direct_steering_strength"] = 20.0
    assert save_ui_settings_if_changed(state, path) is True

    loaded = load_ui_settings(path)
    assert loaded["direct_steering_targets"] == "L3-N7\nL4-N8"
    assert loaded["direct_steering_strength"] == 20.0
    assert loaded["map_rank_layout"] is False
    assert "unrelated_key" not in loaded

    fresh = {"direct_steering_strength": 4.0}
    apply_ui_settings(fresh, path)
    assert fresh["direct_steering_strength"] == 20.0
    assert fresh["_ui_settings_loaded"] is True
    # second apply is a no-op for the session
    fresh["direct_steering_strength"] = 1.0
    apply_ui_settings(fresh, path)
    assert fresh["direct_steering_strength"] == 1.0


def test_ui_settings_survive_corrupt_or_missing_file(tmp_path) -> None:
    missing = tmp_path / "missing.json"
    assert load_ui_settings(missing) == {}
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not json", encoding="utf-8")
    assert load_ui_settings(corrupt) == {}
    state = {"direct_steering_strength": 4.0}
    apply_ui_settings(state, corrupt)
    assert state["direct_steering_strength"] == 4.0


def test_keep_ui_settings_alive_reassigns_only_present_keys() -> None:
    state = {"direct_steering_targets": "L1-N1", "other": 1}
    keep_ui_settings_alive(state)
    assert state["direct_steering_targets"] == "L1-N1"
    assert set(state) == {"direct_steering_targets", "other"}
    assert "direct_steering_strength" in PERSISTED_UI_KEYS


def test_jacobian_corpus_widget_key_is_persisted() -> None:
    assert "jlens_fit_corpus_path" in PERSISTED_UI_KEYS
    assert "jlens_fit_corpus" not in PERSISTED_UI_KEYS
    main_source = Path("main.py").read_text(encoding="utf-8")
    assert 'value=str(sample_path), key="jlens_fit_corpus_path"' not in main_source


def test_prune_experiments_deletes_oldest_until_under_cap(tmp_path, monkeypatch) -> None:
    import glass_skull.experiment_store as store

    exp_dir = tmp_path / "experiments"
    monkeypatch.setattr(store, "EXPERIMENT_DIR", exp_dir)
    for index in range(6):
        run = exp_dir / f"2026070{index}_000000_run{index}"
        run.mkdir(parents=True)
        (run / "artifact.json").write_text(json.dumps({"pad": "x" * 1000}), encoding="utf-8")

    # cap that fits ~2 runs; keep_min=3 must win over the byte budget
    deleted = prune_experiments(2200, keep_min=3)
    remaining = sorted(p.name for p in exp_dir.iterdir())
    assert deleted == ["20260700_000000_run0", "20260701_000000_run1", "20260702_000000_run2"]
    assert remaining == ["20260703_000000_run3", "20260704_000000_run4", "20260705_000000_run5"]

    # disabled cap deletes nothing
    assert prune_experiments(0) == []
    # already under cap deletes nothing
    assert prune_experiments(10**9) == []


def test_prune_keep_latest_dumps_all_but_newest_and_pinned(tmp_path, monkeypatch) -> None:
    import glass_skull.experiment_store as store

    exp_dir = tmp_path / "experiments"
    monkeypatch.setattr(store, "EXPERIMENT_DIR", exp_dir)
    for index in range(4):
        run = exp_dir / f"2026070{index}_000000_run{index}"
        run.mkdir(parents=True)
        (run / "artifact.json").write_text("{}", encoding="utf-8")

    deleted = store.prune_experiments_keep_latest(pinned={"20260701_000000_run1"})
    remaining = sorted(path.name for path in exp_dir.iterdir())
    assert deleted == ["20260700_000000_run0", "20260702_000000_run2"]
    assert remaining == ["20260701_000000_run1", "20260703_000000_run3"]
