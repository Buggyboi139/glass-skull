"""Durable UI settings.

Two problems solved here:

1. Streamlit deletes widget-backed session state for any widget that is not
   instantiated during a script run. The run lifecycle ends with `st.rerun()`
   inside `render_run_section()`, which interrupts the script before the
   steering/map panels render, so their widget values were wiped after every
   run. `keep_ui_settings_alive()` re-assigns each key programmatically at the
   top of every run, which marks it as app state that survives widget cleanup.

2. Values should survive app restarts. The persisted subset is written to
   `data/ui_settings.json` whenever it changes and loaded once per session.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, MutableMapping

from .config import DATA_DIR

UI_SETTINGS_PATH = DATA_DIR / "ui_settings.json"

PERSISTED_UI_KEYS = [
    # steering pipeline
    "direct_steering_targets",
    "direct_steering_strength",
    "direct_steering_previous_strength",
    "direct_steering_direction",
    "direct_steering_token_scope",
    # map settings
    "map_top_k",
    "map_background_opacity",
    "map_edge_threshold",
    "map_show_aggregate_heatmap",
    "map_show_secondary_branches",
    "map_rank_layout",
    "map_visualization_mode",
    "map_compare_hide_common",
    # generation settings
    "max_new_tokens",
    "temperature",
    "trace_prompt",
    # experiment retention
    "experiments_max_gb",
    # workspace tab + activation graft
    "command_deck_tab",
    "graft_positive_prompts",
    "graft_negative_prompts",
    "graft_concept_label",
    "graft_target_prompts",
    "graft_mode",
    "graft_scope",
    "graft_strength_mult",
    # chat tab
    "graft_chat_concept",
    # Jacobian Lens tab
    "jlens_top_k",
    "jlens_layer_stride",
    "jlens_position_window",
    "jlens_fit_prompts",
    "jlens_fit_stride",
    "jlens_fit_ridge",
    "jlens_fit_corpus_path",
    "jlens_intervention_strength",
    "jlens_auto_trace",
]


def _settings_path(path: str | Path | None) -> Path:
    return Path(path) if path is not None else UI_SETTINGS_PATH


def load_ui_settings(path: str | Path | None = None) -> dict[str, Any]:
    target = _settings_path(path)
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    return {key: payload[key] for key in PERSISTED_UI_KEYS if key in payload}


def apply_ui_settings(state: MutableMapping[str, Any], path: str | Path | None = None) -> None:
    """Overlay persisted values once per session, after defaults are seeded."""
    if state.get("_ui_settings_loaded"):
        return
    state["_ui_settings_loaded"] = True
    for key, value in load_ui_settings(path).items():
        state[key] = value


def keep_ui_settings_alive(state: MutableMapping[str, Any]) -> None:
    """Re-assign persisted keys so Streamlit widget cleanup cannot drop them
    when an early st.rerun() skips the widgets that own them."""
    for key in PERSISTED_UI_KEYS:
        if key in state:
            state[key] = state[key]


def save_ui_settings_if_changed(state: MutableMapping[str, Any], path: str | Path | None = None) -> bool:
    snapshot = {key: state[key] for key in PERSISTED_UI_KEYS if key in state}
    if snapshot == state.get("_ui_settings_saved_snapshot"):
        return False
    target = _settings_path(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(snapshot, indent=2, default=str), encoding="utf-8")
    except OSError:
        return False
    state["_ui_settings_saved_snapshot"] = snapshot
    return True
