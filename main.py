from __future__ import annotations

import json
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from glass_skull import ui_theme as ui
from glass_skull.activation_map import build_activation_map_payload, build_model_meta, managed_backend_process_model_path
from glass_skull.activation_map_view import activation_map_html, render_activation_map
from glass_skull.activation_patch import (
    build_activation_patch_backend_payload,
    build_activation_patch_recipe,
    compare_patch_outputs,
)
from glass_skull.behavior_profiles import get_behavior_profile
from glass_skull.behavior_scoring import score_run_artifact
from glass_skull.chat_store import load_chat, save_chat
from glass_skull.config import DEFAULT_BATCH_MESSAGES, LOG_DIR, default_gguf_model_path_text, ensure_dirs, seed_batch_prompt_default, seed_missing_defaults
from glass_skull.direct_activation_steering import (
    MAX_DIRECT_ACTIVATION_STEERING_TARGETS,
    build_direct_activation_steering_payload,
    parse_activation_node_ids,
    selected_activation_target_from_group,
)
from glass_skull.activation_graft import (
    MODE_LABELS,
    SCOPE_LABELS,
    append_concept_benchmark,
    build_concept,
    latest_saved_run_for_concept,
    list_saved_runs,
    list_concepts,
    load_concept,
    load_run,
    keep_pinned_concept,
    parse_prompt_pairs,
    release_concept,
    run_steering,
    save_run_pin,
    steering_payload_from_concept,
    unsave_run,
)
from glass_skull.benchmarks import BENCHMARK_MAX_QUESTIONS, list_benchmarks, load_benchmark, run_benchmark
from glass_skull.experiment_store import create_experiment_dir, latest_run_artifacts, load_pinned_runs, load_run_artifact, prune_experiments, prune_experiments_keep_latest, save_activation_patch_recipe, toggle_pinned_run, write_json, write_run_artifact
from glass_skull.fuzzing import run_fuzz_experiment
from glass_skull.llama_client import (
    ServerNoAnswer,
    activation_patch_diagnostic,
    activation_patch_supported,
    chat_completion,
    check_server,
    direct_activation_steering_supported,
    apply_chat_template_messages,
    attach_lens,
    detach_lens,
    get_glass_info,
    get_lens_status,
    jacobian_lens_fit_supported,
    jacobian_lens_supported,
    lens_direction,
    list_model_items,
    tokenize_content,
    trace_glass_prompt,
    trace_vectors_supported,
    steering_project_out_supported,
)
from glass_skull.jacobian_lens import (
    CORPUS_DIR,
    default_fit_layers,
    ensure_jlens_dirs,
    fit_lens,
    heatmap_frame,
    lens_dir_for,
    list_lenses,
    load_corpus_file,
    merge_interventions,
    model_lens_fingerprint,
)
from glass_skull.llama_paths import DEFAULT_LLAMA_SERVER
from glass_skull.logger import log_run
from glass_skull.model_context import local_gguf_context
from glass_skull.node_annotations import NODE_ANNOTATION_PATH, add_tag, delete_tag, list_tags_for_model, resolve_tagged_nodes, upsert_annotation
from glass_skull.prompt_loader import load_jsonl, load_txt
from glass_skull.reports import latest_reports, report_path_for_artifact, write_run_report
from glass_skull.router_models import select_router_model_id
from glass_skull.run_artifacts import (
    activation_path_df,
    batch_heatmap_df,
    build_run_artifact,
    dimension_frequency_df,
    label_heatmap_df,
    llama_trace_unavailable_reason,
    normalize_llama_trace,
    trace_unavailable_row,
)
from glass_skull.ui_local import (
    LOCAL_TABS,
    append_map_batch_history,
    batch_items_from_inputs,
    dashboard_context,
    map_batch_navigation_state,
    move_map_batch_history,
    new_run_id,
    seed_map_batch_history,
)
from glass_skull.ui_settings import PERSISTED_UI_KEYS, UI_SETTINGS_PATH, apply_ui_settings, keep_ui_settings_alive, save_ui_settings_if_changed
from glass_skull.tooltip_generator import STEER_CONTROL_METADATA, ensure_tooltips, tooltip_text
from glass_skull.visuals import batch_activation_heatmap, dim_frequency_fig, gguf_tensor_shape_scatter_fig, label_activation_heatmap


st.set_page_config(page_title="Operation Glass Skull", layout="wide", initial_sidebar_state="collapsed")
ensure_dirs()
ui.inject_theme()

CHAT_BACKEND_LOCAL = "Local GGUF server (llama.cpp)"
CHAT_BACKEND_CANONICAL = "llama.cpp"
DEFAULT_CHAT_INPUT = "hi"
# Live-verified on gemma-4 26B: resid_pre activations at map nodes run |10-25|+,
# so deltas well below that are mathematically applied but behaviorally inert.
# Size strength relative to the node activation values shown on the map.
DEFAULT_DIRECT_STEERING_STRENGTH = 4.0
SEND_LIFECYCLE_LOG = LOG_DIR / "send_lifecycle.jsonl"
AUTO_LOAD_ARTIFACT_MAX_BYTES = 50 * 1024 * 1024
ROUTER_MODEL_REFRESH_TIMEOUT = 0.75
ROUTER_MODEL_SELECTOR_KEYS = ("command_deck_model_selector", "settings_model_selector")
GRAFT_STRENGTH_MIN = 0.1
GRAFT_STRENGTH_MAX = 3.0


def normalize_chat_backend(label: str) -> str:
    return CHAT_BACKEND_CANONICAL


def chat_backend_display(canonical: str) -> str:
    return CHAT_BACKEND_LOCAL


def ensure_widget_choice(key: str, options: list[Any], default: Any) -> Any:
    if not options:
        return default
    selected_default = default if default in options else options[0]
    if st.session_state.get(key) not in options:
        st.session_state[key] = selected_default
    return st.session_state[key]


def ensure_segmented_choice(key: str, options: list[Any], default: Any) -> Any:
    """ensure_widget_choice for a segmented control, where a click on the
    chosen option clears it: that option stays instead of the default."""
    kept_key = f"{key}_kept"
    st.session_state[kept_key] = ensure_widget_choice(key, options, st.session_state.get(kept_key, default))
    return st.session_state[kept_key]


def log_send_event(event: str, **fields: Any) -> None:
    entry = {
        "timestamp": datetime.now().isoformat(timespec="milliseconds"),
        "event": event,
        **fields,
    }
    try:
        SEND_LIFECYCLE_LOG.parent.mkdir(parents=True, exist_ok=True)
        with SEND_LIFECYCLE_LOG.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, default=str, ensure_ascii=False) + "\n")
    except Exception:
        pass
    try:
        history = list(st.session_state.get("send_lifecycle_events", []))
        history.append(entry)
        st.session_state.send_lifecycle_events = history[-80:]
    except Exception:
        pass


def seeded_chat_input() -> str | None:
    with st.form("chat_prompt_form", clear_on_submit=True):
        prompt = st.text_input("Send a local prompt", value=DEFAULT_CHAT_INPUT, key="chat_prompt_text")
        submitted = st.form_submit_button("Send", width="stretch")
    return prompt if submitted else None


def init_state() -> None:
    defaults = {
        "chat_messages": [],
        "last_output": "",
        "last_run_id": None,
        "active_run_id": None,
        "active_run_mode": "Single message",
        "llama_url": "http://127.0.0.1:8080",
        "llama_status": None,
        "router_model_items": [],
        "router_models_auto_refreshed": False,
        "router_models_refreshed_url": "",
        "router_model_selector_sync_alias": "",
        "router_model_pending_alias": "",
        "router_model_error": "",
        "command_deck_model_selector": "",
        "settings_model_selector": "",
        "llama_model_alias": "",
        "llama_model_path": default_gguf_model_path_text(),
        "activeModelFingerprint": "",
        "activeLiveModelFingerprint": "",
        "modelArtifactsInvalidated": False,
        "llama_server_bin": str(DEFAULT_LLAMA_SERVER),
        "max_new_tokens": 80,
        "temperature": 0.8,
        "trace_prompt": True,
        "experiments_max_gb": 20.0,
        "direct_steering_enabled": True,
        "direct_steering_targets": "",
        "direct_steering_direction": "Toward",
        "direct_steering_strength": DEFAULT_DIRECT_STEERING_STRENGTH,
        "direct_steering_previous_strength": DEFAULT_DIRECT_STEERING_STRENGTH,
        "direct_steering_token_scope": "all",
        "map_steering_selected_target": None,
        "loaded_activation_patch_recipe": None,
        "last_activation_patch_comparison": None,
        "activation_patch_mode": "zero",
        "activation_patch_strength": 1.0,
        "activation_patch_token_start": 0,
        "activation_patch_token_end": 0,
        "activation_patch_node_start": 0,
        "activation_patch_node_end": 0,
        "activation_patch_layer": 0,
        "activation_patch_prompt": "",
        "local_dashboard_trace": None,
        "local_dashboard_trace_meta": {},
        "local_dashboard_trace_counter": 0,
        "last_batch_result": None,
        "last_fuzz_result": None,
        "last_behavior_artifact": None,
        "last_behavior_scores": pd.DataFrame(),
        "behavior_run_history": [],
        "behavior_profile": "concise_helpfulness",
        "batch_pasted_prompts": DEFAULT_BATCH_MESSAGES,
        "batch_pasted_prompts_user_set": False,
        "batch_pasted_prompts_source": "default",
        "last_run_status": {},
        "server_check_status": "",
        "settings_status": "",
        "map_visualization_mode": "",
        "map_selected_prompt": None,
        "map_selected_batch": None,
        "map_selected_token": None,
        "map_selected_prompt_choice": "auto",
        "map_selected_batch_choice": "auto",
        "map_selected_token_choice": "all_prompt_tokens",
        "map_token_selection_mode": "all_prompt_tokens",
        "map_top_k": 8,
        "map_background_opacity": 0.24,
        "map_edge_threshold": 0.0,
        "map_show_aggregate_heatmap": False,
        "map_show_secondary_branches": True,
        "map_individual_token_colors": False,
        "map_rank_layout": True,
        "map_compare_hide_common": True,
        "command_deck_tab": "micro",
        "graft_positive_prompts": "",
        "graft_negative_prompts": "",
        "graft_concept_label": "",
        "graft_target_prompts": "",
        "graft_mode": "difference",
        "graft_scope": "generated",
        "graft_strength_mult": 1.0,
        "graft_last_concept_id": "",
        "graft_last_run": None,
        "graft_status": "",
        "graft_run_scope_override": "",
        "graft_run_scope_override_concept_id": "",
        "graft_pin_title": "",
        "graft_pin_notes": "",
        "graft_pin_editor_run_id": "",
        "graft_selected_saved_pin": "",
        "graft_saved_pin_title": "",
        "graft_saved_pin_notes": "",
        "graft_saved_pin_editor_id": "",
        "graft_chat_messages": [],
        "graft_chat_status": "",
        "graft_chat_concept": "none",
        "graft_chat_strength_seeded_for": "",
        "jlens_chat_messages": [],
        "jlens_interventions": [],
        "jlens_active_lens": "",
        "jlens_last_trace": None,
        "jlens_selected_cell": None,
        "jlens_status": "",
        "jlens_top_k": 5,
        "jlens_layer_stride": 2,
        "jlens_position_window": 48,
        "jlens_fit_prompts": 100,
        "jlens_fit_stride": 3,
        "jlens_fit_ridge": 1e-4,
        "jlens_fit_corpus_path": str(CORPUS_DIR / "sample_corpus.txt"),
        "jlens_intervention_strength": 1.0,
        "jlens_auto_trace": True,
        "map_compare_prompt_a": "",
        "map_compare_prompt_b": "",
        "map_compare_prompt_a_widget": "",
        "map_compare_prompt_b_widget": "",
        "map_compare_activation_threshold": 0.20,
        "map_annotation_selected_group": "",
        "map_annotation_selected_group_widget_pending": "",
        "map_component_last_selection_event": "",
        "map_annotation_new_tag": "",
        "map_annotation_status": "",
        "map_batch_history": [],
        "map_batch_index": -1,
        "map_aggregate_group": "label",
        "selected_tag_filter": [],
        "last_report_path": "",
        "last_artifact_path": "",
        "last_sent_payload_trace": {},
        "last_tokenization_trace": {},
        "send_busy": False,
        "send_lifecycle_events": [],
    }
    seed_missing_defaults(st.session_state, defaults)
    seed_batch_prompt_default(st.session_state)
    apply_ui_settings(st.session_state)
    keep_ui_settings_alive(st.session_state)


def plot_if_present(fig, key_hint: str = "plot") -> None:
    if fig is not None:
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color=ui.TEXT, family="Audiowide, sans-serif"),
            title_font=dict(color=ui.TEXT, size=15),
        )
        st.plotly_chart(fig, width="stretch", key=f"{key_hint}_{id(fig)}")


def active_model_label() -> str:
    return st.session_state.get("llama_model_alias") or Path(st.session_state.get("llama_model_path", "")).name or "local"


def _state_float(key: str, default: float) -> float:
    try:
        return float(st.session_state.get(key, default))
    except (TypeError, ValueError):
        return default


def apply_direct_steering_quick_toggle(enabled: bool) -> None:
    current_strength = _state_float("direct_steering_strength", DEFAULT_DIRECT_STEERING_STRENGTH)
    previous_strength = _state_float("direct_steering_previous_strength", DEFAULT_DIRECT_STEERING_STRENGTH)
    if enabled:
        restored_strength = current_strength if current_strength > 0 else previous_strength
        if restored_strength <= 0:
            restored_strength = DEFAULT_DIRECT_STEERING_STRENGTH
        st.session_state.direct_steering_strength = restored_strength
        st.session_state.direct_steering_previous_strength = restored_strength
        st.session_state.direct_steering_enabled = True
    else:
        if current_strength > 0:
            st.session_state.direct_steering_previous_strength = current_strength
        st.session_state.direct_steering_strength = 0.0
        st.session_state.direct_steering_enabled = False


def sync_direct_steering_quick_toggle() -> None:
    st.session_state.direct_steering_quick_toggle = _state_float("direct_steering_strength", 0.0) > 0


def handle_direct_steering_quick_toggle() -> None:
    apply_direct_steering_quick_toggle(bool(st.session_state.get("direct_steering_quick_toggle")))


def serialize_payload(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False)


def record_last_sent_payload(snapshot: dict[str, Any], *, run_id: str, prompt: str, backend: str) -> None:
    payload = snapshot.get("payload") if isinstance(snapshot.get("payload"), dict) else {}
    prompt_id = snapshot.get("prompt_id", 0)
    prompt_text = str(snapshot.get("prompt") or prompt)
    st.session_state.last_sent_payload_trace = {
        "run_id": run_id,
        "prompt_id": prompt_id,
        "prompt": prompt_text,
        "backend": backend,
        "model": active_model_label(),
        "method": snapshot.get("method", "POST"),
        "endpoint": snapshot.get("endpoint", ""),
        "url": snapshot.get("url", ""),
        "payload": payload,
        "serialized_payload": serialize_payload(payload),
        "captured_at": datetime.now().isoformat(timespec="seconds"),
    }
    st.session_state.last_tokenization_trace = {}


def persist_tokenization_trace(tokenization_trace: dict[str, Any]) -> None:
    artifact = st.session_state.get("last_behavior_artifact")
    if not isinstance(artifact, dict) or not artifact:
        return

    artifact.setdefault("summary", {})["tokenization_trace"] = tokenization_trace
    trace_run_id = str(tokenization_trace.get("run_id") or "")
    trace_prompt_id = tokenization_trace.get("prompt_id")
    prompts = artifact.get("prompts", [])
    prompts = prompts if isinstance(prompts, list) else []
    for prompt in prompts:
        if trace_prompt_id is not None and prompt.get("prompt_id") != trace_prompt_id:
            continue
        metadata = prompt.setdefault("metadata", {})
        if trace_run_id and str(metadata.get("run_id") or artifact.get("run_id") or "") != trace_run_id:
            continue
        metadata["tokenization_trace"] = tokenization_trace
        break

    st.session_state.last_behavior_artifact = artifact
    artifact_path = st.session_state.get("last_artifact_path")
    if artifact_path:
        write_run_artifact(Path(artifact_path), artifact)


def render_tokenization_panel(active_backend: str) -> None:
    ui.section_header("Tokenize", "Token IDs and pieces for the latest sent llama.cpp payload.")
    payload_trace = st.session_state.get("last_sent_payload_trace")
    has_payload = isinstance(payload_trace, dict) and bool(payload_trace.get("serialized_payload"))
    tokenize_clicked = st.button("TOKENIZE", type="primary", width="stretch", disabled=not has_payload)

    if tokenize_clicked and has_payload:
        try:
            tokenized = tokenize_content(
                _active_backend_url(normalize_chat_backend(active_backend)),
                str(payload_trace["serialized_payload"]),
                model_alias=st.session_state.llama_model_alias,
            )
            token_rows = tokenized.get("token_rows") if isinstance(tokenized.get("token_rows"), list) else []
            tokenization_trace = {
                "run_id": payload_trace.get("run_id"),
                "prompt_id": payload_trace.get("prompt_id"),
                "backend": payload_trace.get("backend"),
                "model": payload_trace.get("model"),
                "source_endpoint": payload_trace.get("endpoint"),
                "source_url": payload_trace.get("url"),
                "source_payload": payload_trace.get("payload"),
                "serialized_payload": payload_trace.get("serialized_payload"),
                "token_count": len(token_rows),
                "token_rows": token_rows,
                "raw_response": {key: value for key, value in tokenized.items() if key != "token_rows"},
                "created_at": datetime.now().isoformat(timespec="seconds"),
            }
            st.session_state.last_tokenization_trace = tokenization_trace
            persist_tokenization_trace(tokenization_trace)
        except Exception as exc:
            st.error(f"Tokenization failed: {exc}")

    tokenization_trace = st.session_state.get("last_tokenization_trace")
    token_rows = tokenization_trace.get("token_rows") if isinstance(tokenization_trace, dict) and isinstance(tokenization_trace.get("token_rows"), list) else []

    token_box = st.container(height=300, border=True)
    with token_box:
        if not has_payload:
            ui.empty_state("No sent payload", "Send a single message first.")
            return
        endpoint = str(payload_trace.get("endpoint") or "llama.cpp request")
        with st.chat_message("assistant"):
            st.write(f"{endpoint} | {len(token_rows)} token{'s' if len(token_rows) != 1 else ''}")
            if token_rows:
                st.dataframe(pd.DataFrame(token_rows)[["index", "id", "piece_display"]], width="stretch", hide_index=True)
                piece_stream = "".join(str(row.get("piece_display", "")) for row in token_rows)
                st.code(piece_stream, language="text")
            else:
                st.code(str(payload_trace.get("serialized_payload") or ""), language="json")


def server_status_label(label: str, status) -> str:
    if status is None:
        return f"{label}: unchecked"
    if getattr(status, "online", False):
        latency = getattr(status, "latency_ms", None)
        suffix = f"online ({latency:.0f} ms)" if latency is not None else "online"
        return f"{label}: {suffix}"
    return f"{label}: offline"


def check_configured_server() -> None:
    st.session_state.llama_status = check_server(st.session_state.llama_url, model_alias=st.session_state.llama_model_alias)
    invalidate_live_model_dependent_state(st.session_state, st.session_state.llama_status.glass_info)
    model_items = cache_router_model_items(st.session_state, _router_model_items(st.session_state.llama_status))
    ensure_router_model_alias_from_items(model_items)
    st.session_state.router_models_auto_refreshed = True
    st.session_state.router_models_refreshed_url = str(st.session_state.llama_url).strip()
    st.session_state.router_model_error = ""
    st.session_state.server_check_status = server_status_label("Server", st.session_state.llama_status)


def render_server_status_panel() -> None:
    st.subheader("Server check result")
    st.markdown(
        ui.server_health_inline("Server", st.session_state.llama_url, st.session_state.llama_status),
        unsafe_allow_html=True,
    )
    if st.session_state.get("server_check_status"):
        st.caption(st.session_state.server_check_status)
    status = st.session_state.llama_status
    if status is not None and getattr(status, "error", None):
        st.warning(f"Server: {status.error}")


def format_mode_label(value: str) -> str:
    labels = {
        "auto": "Auto",
        "single_prompt": "Single prompt",
        "batch_overlay": "Batch overlay",
        "aggregate_heatmap": "Aggregate heatmap",
        "compare_prompts": "Compare prompts",
    }
    return labels.get(value, value)


def display_property_rows(rows: list[tuple[str, str]]) -> list[tuple[str, str]]:
    labels = {
        "source": "Source",
        "active_backend": "Runtime",
        "model_alias": "Model alias",
        "model_path": "GGUF model path",
        "architecture": "Architecture",
        "block_count": "Transformer blocks",
        "trace_layer_count": "Traceable layers",
        "embedding_length": "Embedding size",
        "head_count": "Attention heads",
        "head_count_kv": "KV heads",
        "d_head": "Head dimension",
        "context_length": "Context length",
        "tensor_entries": "Tensor entries",
        "tensor_elements": "Tensor elements",
        "metadata_kv_count": "Metadata entries",
        "gguf_version": "GGUF version",
    }
    return [(labels.get(key, key), value) for key, value in rows]


def render_run_status() -> None:
    status = st.session_state.get("last_run_status")
    if not isinstance(status, dict) or not status:
        return
    st.subheader("Run status")
    if status.get("generation_error"):
        st.error(f"Generation failed: {status['generation_error']}")
    elif status.get("run_id"):
        st.success("Generation completed.")
    if status.get("trace_error"):
        st.warning(f"Trace unavailable: {status['trace_error']}")
    elif status.get("trace_captured"):
        st.success("Trace captured.")
    elif status.get("run_id"):
        st.info("Trace skipped.")
    if status.get("map_error"):
        st.warning(f"Map artifact unavailable: {status['map_error']}")
    st.caption(
        " | ".join([
            f"run {status.get('run_id', 'none')}",
            f"backend {status.get('backend', 'unknown')}",
            f"mode {status.get('mode', 'unknown')}",
        ])
    )


def _annotation_prompt_excerpt(group: dict) -> str:
    previews = group.get("promptPreviewList") if isinstance(group.get("promptPreviewList"), list) else []
    text = previews[0] if previews else group.get("promptPreview") or group.get("promptText") or ""
    return str(text).replace("\n", " ").strip()[:220]


def _split_tag_input(value: str) -> list[str]:
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def _group_layer(group: dict[str, Any]) -> int:
    value = group.get("layer")
    if value is None:
        value = str(group.get("layerId") or "L0").replace("L", "")
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def sync_map_annotation_selected_group_widget(labels: dict[str, str], selected_key: str) -> None:
    widget_key = "map_annotation_selected_group_widget"
    pending_key = "map_annotation_selected_group_widget_pending"
    pending_key_value = str(st.session_state.get(pending_key) or "").strip()
    if pending_key_value:
        if pending_key_value in labels:
            st.session_state[widget_key] = pending_key_value
            st.session_state[pending_key] = ""
            return
        st.session_state[pending_key] = ""
    if st.session_state.get(widget_key) not in labels:
        st.session_state[widget_key] = selected_key


def apply_map_multi_selection(selection: dict[str, Any], groups: list[dict[str, Any]]) -> bool:
    """Multi-select (ctrl+click / shift+drag box) auto-submits the selection as
    the direct steering target list, replacing whatever was there."""
    group_ids = selection.get("groupIds")
    if not isinstance(group_ids, list) or not group_ids:
        return False
    by_id = {str(group.get("groupId") or ""): group for group in groups if group.get("groupId")}
    targets: list[dict[str, Any]] = []
    node_ids: list[str] = []
    seen: set[str] = set()
    for group_id in group_ids:
        group = by_id.get(str(group_id or "").strip())
        if group is None:
            continue
        try:
            target = selected_activation_target_from_group(group)
        except Exception:
            continue
        node_id = str(target["node_id"])
        if node_id in seen:
            continue
        seen.add(node_id)
        targets.append(target)
        node_ids.append(node_id)
    if not node_ids:
        return False
    sequence = str(selection.get("sequence") or "").strip()
    if sequence:
        event_key = "|".join(["multi", ",".join(node_ids), sequence])
        if st.session_state.get("map_component_last_selection_event") == event_key:
            return False
        st.session_state.map_component_last_selection_event = event_key
    truncated = len(node_ids) > MAX_DIRECT_ACTIVATION_STEERING_TARGETS
    node_ids = node_ids[:MAX_DIRECT_ACTIVATION_STEERING_TARGETS]
    targets = targets[: len(node_ids)]
    next_targets = "\n".join(node_ids)
    changed = str(st.session_state.get("direct_steering_targets") or "") != next_targets
    st.session_state.direct_steering_targets = next_targets
    st.session_state.map_steering_selected_target = targets[0]
    first_group_id = next((str(g or "").strip() for g in group_ids if str(g or "").strip() in by_id), "")
    if first_group_id and st.session_state.get("map_annotation_selected_group") != first_group_id:
        st.session_state.map_annotation_selected_group = first_group_id
        st.session_state.map_annotation_selected_group_widget_pending = first_group_id
        changed = True
    status = f"Selected {len(node_ids)} node{'s' if len(node_ids) != 1 else ''} for direct steering."
    if truncated:
        status += f" Truncated to the first {MAX_DIRECT_ACTIVATION_STEERING_TARGETS} targets."
    st.session_state.map_annotation_status = status
    return changed


def apply_map_component_selection(selection: dict[str, Any] | None, groups: list[dict[str, Any]]) -> bool:
    if not isinstance(selection, dict):
        return False
    if selection.get("type") == "glass-skull-map-nodes-multi-selected":
        return apply_map_multi_selection(selection, groups)
    if selection.get("type") not in {"glass-skull-map-node-selected", "glass-skull-map-node-send-to-steering"} or selection.get("sourcePane") not in {"box1", "box1-node", "box2", "comparison"}:
        return False
    selected_group = str(selection.get("groupId") or "").strip()
    group = next((group for group in groups if str(group.get("groupId") or "") == selected_group), None)
    if not selected_group or group is None:
        return False
    sequence = str(selection.get("sequence") or "").strip()
    event_key = ""
    if sequence:
        event_key = "|".join([
            str(selection.get("type") or ""),
            str(selection.get("sourcePane") or ""),
            selected_group,
            str(selection.get("layerId") or ""),
            sequence,
        ])
        if st.session_state.get("map_component_last_selection_event") == event_key:
            return False
        st.session_state.map_component_last_selection_event = event_key
    changed = st.session_state.get("map_annotation_selected_group") != selected_group
    if changed:
        st.session_state.map_annotation_selected_group = selected_group
        st.session_state.map_annotation_selected_group_widget_pending = selected_group
    if selection.get("type") == "glass-skull-map-node-send-to-steering":
        target = selected_activation_target_from_group(group)
        node_id = str(target["node_id"])
        existing_targets = [
            item.strip()
            for item in str(st.session_state.get("direct_steering_targets") or "").replace(",", "\n").replace("\r", "\n").split("\n")
            if item.strip()
        ]
        if node_id not in existing_targets:
            if len(existing_targets) < MAX_DIRECT_ACTIVATION_STEERING_TARGETS:
                existing_targets.append(node_id)
            else:
                st.session_state.map_annotation_status = (
                    f"Target limit reached. Remove a node before adding {node_id}."
                )
        next_targets = "\n".join(existing_targets or [node_id])
        target_changed = str(st.session_state.get("direct_steering_targets") or "") != next_targets
        st.session_state.map_steering_selected_target = target
        st.session_state.direct_steering_targets = next_targets
        if target_changed:
            st.session_state.map_annotation_status = f"Added {node_id} for direct steering."
        return changed or target_changed
    return changed


def handle_map_component_selection(selection: dict[str, Any] | None, groups: list[dict[str, Any]]) -> bool:
    changed = apply_map_component_selection(selection, groups)
    if changed and isinstance(selection, dict) and (
        selection.get("type") == "glass-skull-map-node-send-to-steering"
        or selection.get("type") == "glass-skull-map-nodes-multi-selected"
        or selection.get("sourcePane") == "comparison"
    ):
        st.rerun()
    return changed


def render_node_annotation_inspector(payload: dict, artifact: dict | None = None) -> None:
    groups = payload.get("nodeGroups") if isinstance(payload.get("nodeGroups"), list) else []
    if not groups:
        return
    st.subheader("Node tag inspector")
    labels = {
        str(group.get("groupId")): f"{group.get('layerId')} | {group.get('groupId')} | activation {float(group.get('activationValue') or 0):.2f}"
        for group in groups
        if group.get("groupId")
    }
    if not labels:
        return
    selected_key = st.session_state.get("map_annotation_selected_group") or str((payload.get("diagnostics", {}).get("selectedGroup") or {}).get("groupId") or "")
    if selected_key not in labels:
        selected_key = next(iter(labels))
    widget_key = "map_annotation_selected_group_widget"
    sync_map_annotation_selected_group_widget(labels, selected_key)
    selected_group_id = st.selectbox(
        "Node/cluster",
        list(labels),
        format_func=lambda value: labels.get(value, str(value)),
        key=widget_key,
    )
    if st.session_state.get("map_annotation_selected_group") != selected_group_id:
        st.session_state.map_annotation_selected_group = selected_group_id
    st.caption("Use this Node/cluster selector as the source of truth for steering. Box 1 and Box 2 node clicks sync this selector.")
    group = next((item for item in groups if str(item.get("groupId")) == str(selected_group_id)), groups[0])
    annotation_ids = [item for item in group.get("annotationIds", []) if item]
    match_type = str(group.get("annotationMatchType") or "none")
    tags = list(group.get("annotationTags") or [])
    st.caption(f"annotation match: {match_type}")
    st.write("Tags: " + ", ".join(tags) if tags else "Tags: none")

    if st.button("Use For Steering", key="map_use_for_steering", width="stretch"):
        try:
            target = selected_activation_target_from_group(group)
            st.session_state.map_steering_selected_target = target
            st.session_state.direct_steering_targets = str(target["node_id"])
            st.session_state.map_annotation_status = f"Selected {target['node_id']} for direct steering."
            st.rerun()
        except Exception as exc:
            st.error(f"Could not use this node for steering: {exc}")

    if st.button("Create patch from selected node", key="map_create_activation_patch", width="stretch"):
        try:
            recipe = _seed_activation_patch_from_group(group, artifact or latest_behavior_artifact())
            st.session_state.map_annotation_status = f"Created {recipe['mode']} patch recipe for {group.get('nodeId') or group.get('groupId')}."
            st.rerun()
        except Exception as exc:
            st.error(f"Could not create activation patch recipe: {exc}")

    annotation_id = annotation_ids[0] if annotation_ids else ""
    c1, c2 = st.columns([1, 1])
    with c1:
        new_tag = st.text_input("Add tag", key="map_annotation_new_tag", placeholder="comedy")
        if st.button("Save tag", key="map_annotation_save_tag", width="stretch"):
            try:
                if annotation_id:
                    add_tag(annotation_id, new_tag)
                else:
                    upsert_annotation(
                        payload.get("modelMeta"),
                        layer=_group_layer(group),
                        cluster_id=group.get("clusterId") or group.get("groupId"),
                        node_id=group.get("nodeId") or group.get("groupId"),
                        node_range=group.get("nodeRange"),
                        tags=_split_tag_input(new_tag),
                        created_from={
                            "run_id": payload.get("diagnostics", {}).get("runId"),
                            "prompt_id": group.get("promptId"),
                            "batch_id": group.get("batchId"),
                            "token_id": group.get("tokenIndex"),
                            "prompt_excerpt": _annotation_prompt_excerpt(group),
                        },
                    )
                st.session_state.map_annotation_status = "Saved tag."
                st.rerun()
            except Exception as exc:
                st.error(f"Could not save tag: {exc}")
    with c2:
        if tags:
            tag_to_delete = st.selectbox("Delete tag", tags, key="map_annotation_delete_tag_choice")
            if st.button("Delete tag", key="map_annotation_delete_tag", width="stretch", disabled=not annotation_id):
                try:
                    delete_tag(annotation_id, tag_to_delete)
                    st.session_state.map_annotation_status = "Deleted tag."
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not delete tag: {exc}")
        else:
            ui.empty_state("No saved tags", "Add a tag to persist this node for the active model.")
    if st.session_state.get("map_annotation_status"):
        st.success(st.session_state.map_annotation_status)


def steer_help(control_id: str, tooltips: dict | None = None) -> str | None:
    entries = tooltips if isinstance(tooltips, dict) else ensure_tooltips("steer", STEER_CONTROL_METADATA)
    return tooltip_text(entries.get(control_id))


def sync_batch_prompt_widget_state() -> None:
    seed_batch_prompt_default(st.session_state)
    current = st.session_state.get("batch_pasted_prompts", DEFAULT_BATCH_MESSAGES)
    if st.session_state.get("batch_pasted_prompts_widget") != current:
        st.session_state.batch_pasted_prompts_widget = current


def update_batch_prompts_from_widget() -> None:
    st.session_state.batch_pasted_prompts = st.session_state.get("batch_pasted_prompts_widget", "")
    st.session_state.batch_pasted_prompts_user_set = True
    st.session_state.batch_pasted_prompts_source = "user"


def local_summary(local_context: dict | None) -> dict:
    local_context = local_context or {}
    return {
        "model_name": local_context.get("display_name") or active_model_label(),
        "backend": "llama.cpp",
        "device": "local",
        "layers": int(local_context.get("trace_layer_count") or local_context.get("block_count") or 1),
        "gguf_block_count": int(local_context.get("block_count") or 0),
        "gguf_trace_layer_count": int(local_context.get("trace_layer_count") or local_context.get("block_count") or 0),
        "heads": int(local_context.get("head_count") or 1),
        "d_model": int(local_context.get("embedding_length") or 0),
        "d_head": int(local_context.get("d_head") or 0),
        "d_mlp": int(local_context.get("d_mlp") or 0),
        "vocab_size": 0,
        "parameters": int(local_context.get("tensor_elements") or 0),
        "dtype": "gguf",
    }


def _positive_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        result = int(value)
    except (TypeError, ValueError):
        return None
    return result if result > 0 else None


def _trace_layer_count_from_glass_info(info: dict | None) -> int | None:
    if not isinstance(info, dict):
        return None
    count = _positive_int(info.get("layers"))
    if count is not None:
        return count
    layers = info.get("layers")
    if isinstance(layers, list) and layers:
        return len(layers)
    meta = info.get("meta")
    if isinstance(meta, dict):
        return _positive_int(meta.get("n_layer"))
    return None


def model_identity_diagnostics(
    ui_selected_model_path: str | None,
    backend_info: dict | None,
    backend_process_model_path: str | None = None,
    ui_selected_model_name: str | None = None,
) -> dict:
    def normal_path(value: object) -> str:
        text = str(value or "").strip()
        if not text:
            return ""
        try:
            return str(Path(text).expanduser().resolve(strict=False))
        except Exception:
            return text

    def backend_path(info: dict | None) -> str:
        if not isinstance(info, dict):
            return ""
        model = info.get("model") if isinstance(info.get("model"), dict) else {}
        for source in (model, info):
            for key in ("path", "model_path", "modelPath"):
                value = source.get(key)
                if value:
                    return str(value)
        return ""

    def backend_name(info: dict | None) -> str:
        if not isinstance(info, dict):
            return ""
        model = info.get("model") if isinstance(info.get("model"), dict) else {}
        for source in (model, info):
            for key in ("id", "name", "model", "model_name", "modelName"):
                value = source.get(key)
                if value:
                    return str(value)
        return ""

    ui_path = str(ui_selected_model_path or "")
    ui_name = str(ui_selected_model_name or "").strip()
    info_path = backend_path(backend_info)
    info_name = backend_name(backend_info)
    process_path = str(backend_process_model_path or "")
    mismatches = []
    if ui_path and info_path and normal_path(ui_path) != normal_path(info_path):
        mismatches.append("UI selected model path differs from backend info model path")
    if ui_path and process_path and normal_path(ui_path) != normal_path(process_path):
        mismatches.append("UI selected model path differs from backend process model path")
    if info_path and process_path and normal_path(info_path) != normal_path(process_path):
        mismatches.append("backend info model path differs from backend process model path")
    if not info_path and ui_name and info_name and ui_name.lower() != "local" and ui_name != info_name:
        mismatches.append("UI selected model name differs from backend info model name")
    return {
        "uiSelectedModelPath": ui_path,
        "uiSelectedModelName": ui_name,
        "backendInfoModelPath": info_path,
        "backendInfoModelName": info_name,
        "backendProcessModelPath": process_path,
        "modelIdentityMismatch": bool(mismatches),
        "mismatchSummary": "; ".join(mismatches),
    }


def resolve_trace_plan(
    base_url: str,
    model_alias: str | None,
    summary: dict | None,
    *,
    ui_model_path: str | None = None,
    backend_process_model_path: str | None = None,
    explicit_layers: list[int] | None = None,
) -> dict:
    info = None
    count = None
    info_error = ""
    try:
        info = get_glass_info(base_url, model_alias=model_alias)
        count = _trace_layer_count_from_glass_info(info)
    except Exception as exc:
        info_error = str(exc)
    if explicit_layers is not None:
        layers = sorted({max(0, int(layer)) for layer in explicit_layers})
        source = "explicit_user_override"
    else:
        if count is None and isinstance(summary, dict):
            count = _positive_int(summary.get("layers"))
        if count is None:
            layers = [0]
            source = "fallback"
        else:
            max_layer = count - 1
            layers = [min(max(layer, 0), max_layer) for layer in range(count)] or [0]
            source = "backend_info" if info is not None else "gguf_metadata"
    identity = model_identity_diagnostics(
        ui_model_path,
        info,
        backend_process_model_path=backend_process_model_path,
        ui_selected_model_name=model_alias,
    )
    return {
        "layers": layers,
        "source": source,
        "backend_info": info,
        "backend_info_error": info_error,
        **identity,
        "traceRequestedMinLayer": min(layers) if layers else None,
        "traceRequestedMaxLayer": max(layers) if layers else None,
        "traceRequestedLayerCount": len(layers),
    }


def resolve_trace_layers(base_url: str, model_alias: str | None, summary: dict | None) -> list[int]:
    return resolve_trace_plan(base_url, model_alias, summary)["layers"]


def clear_model_dependent_state(state) -> None:
    clear_values = {
        "llama_status": None,
        "local_dashboard_trace": None,
        "local_dashboard_trace_meta": {},
        "last_batch_result": None,
        "last_fuzz_result": None,
        "last_behavior_artifact": None,
        "last_behavior_scores": pd.DataFrame,
        "last_artifact_path": "",
        "last_sent_payload_trace": {},
        "last_tokenization_trace": {},
        "map_selected_prompt": None,
        "map_selected_batch": None,
        "map_selected_token": None,
        "map_selected_prompt_choice": "auto",
        "map_selected_batch_choice": "auto",
        "map_selected_token_choice": "all_prompt_tokens",
        "map_token_selection_mode": "all_prompt_tokens",
        "map_individual_token_colors": False,
        "map_annotation_selected_group": "",
        "map_annotation_selected_group_widget": "",
        "map_annotation_selected_group_widget_pending": "",
        "map_component_last_selection_event": "",
        "map_steering_selected_target": None,
        "map_batch_history": [],
        "map_batch_index": -1,
        "map_compare_prompt_a": "",
        "map_compare_prompt_b": "",
        "map_compare_prompt_a_widget": "",
        "map_compare_prompt_b_widget": "",
        "jlens_chat_messages": [],
        "jlens_interventions": [],
        "jlens_active_lens": "",
        "jlens_last_trace": None,
        "jlens_selected_cell": None,
        "jlens_status": "",
    }
    for key, value in clear_values.items():
        state[key] = value() if callable(value) else value
    state["modelArtifactsInvalidated"] = True


def model_backend_snapshot(state) -> tuple[str, str, str]:
    keys = ("llama_model_path", "llama_model_alias", "llama_url")
    return tuple(str(state.get(key) or "").strip() for key in keys)


def invalidate_model_dependent_state(state, model_path: str | None, model_alias: str | None) -> bool:
    fingerprint = f"{str(model_path or '').strip()}|{str(model_alias or '').strip()}"
    if not state.get("activeModelFingerprint"):
        state["activeModelFingerprint"] = fingerprint
        return False
    if state.get("activeModelFingerprint") == fingerprint:
        return False
    state["activeModelFingerprint"] = fingerprint
    clear_model_dependent_state(state)
    return True


def invalidate_live_model_dependent_state(state, glass_info: dict[str, Any] | None) -> bool:
    info = glass_info if isinstance(glass_info, dict) else {}
    model = info.get("model") if isinstance(info.get("model"), dict) else {}
    live_path = str(model.get("path") or "").strip()
    live_id = str(model.get("id") or "").strip()
    if not live_path and not live_id:
        return False
    fingerprint = "|".join([
        live_path,
        live_id,
        str(info.get("embedding_width") or ""),
        str(info.get("layers") or ""),
    ])
    if not state.get("activeLiveModelFingerprint"):
        state["activeLiveModelFingerprint"] = fingerprint
        return False
    if state.get("activeLiveModelFingerprint") == fingerprint:
        return False
    current_status = state.get("llama_status")
    state["activeLiveModelFingerprint"] = fingerprint
    clear_model_dependent_state(state)
    state["llama_status"] = current_status
    if live_path and state.get("llama_model_path"):
        # the path in use was the old weights': kept, every trace would be
        # refused as a mismatch until another model was picked
        state["llama_model_path"] = live_path
        state["activeModelFingerprint"] = f"{live_path}|{str(state.get('llama_model_alias') or '').strip()}"
    return True


def invalidate_if_model_backend_changed(state, before: tuple[str, str, str, str]) -> bool:
    after = model_backend_snapshot(state)
    if after == before:
        return False
    changed = invalidate_model_dependent_state(state, state.get("llama_model_path", ""), state.get("llama_model_alias", ""))
    if not changed:
        clear_model_dependent_state(state)
    return True


def set_local_dashboard_trace(trace_payload: dict, prompt: str, backend: str, model_label: str) -> None:
    st.session_state.local_dashboard_trace = trace_payload
    st.session_state.local_dashboard_trace_counter = int(st.session_state.get("local_dashboard_trace_counter", 0)) + 1
    prompt_info = trace_payload.get("prompt", {}) if isinstance(trace_payload.get("prompt"), dict) else {}
    st.session_state.local_dashboard_trace_meta = {
        "prompt": prompt,
        "backend": backend,
        "trace_model": model_label,
        "updated_at": datetime.now().strftime("%H:%M:%S"),
        "token_count": prompt_info.get("n_tokens_total", "-"),
        "run": st.session_state.local_dashboard_trace_counter,
        "run_id": st.session_state.get("active_run_id"),
    }


def single_trace_artifact_from_llama(
    trace_payload: dict,
    dash_meta: dict,
    output: str = "",
    error: str | None = None,
    trace_error: str | None = None,
) -> dict:
    run_id = str(st.session_state.get("active_run_id") or dash_meta.get("run_id") or "single")
    trace_rows = normalize_llama_trace(
        trace_payload,
        prompt_id=0,
        label="single",
        metadata={"run_id": run_id, "mode": "Single message"},
    )
    if not trace_rows:
        reason = trace_error or llama_trace_unavailable_reason(trace_payload)
        trace_rows = [trace_unavailable_row(run_id, 0, "single", "llama.cpp", reason)]
    summary = {}
    if isinstance(dash_meta.get("backend_info"), dict):
        summary["backend_info"] = dash_meta.get("backend_info")
    if isinstance(dash_meta.get("trace_layers"), list):
        summary["layers"] = list(dash_meta.get("trace_layers") or [])
    if isinstance(dash_meta.get("trace_plan"), dict):
        summary["trace_plan"] = dash_meta.get("trace_plan")
    return build_run_artifact(
        run_id=run_id,
        mode="Single message",
        backend=str(dash_meta.get("backend", "llama.cpp")),
        model=str(dash_meta.get("trace_model", active_model_label())),
        prompts=[{
            "prompt_id": 0,
            "label": "single",
            "prompt": str(dash_meta.get("prompt", "")),
            "output": output,
            "error": error,
            "elapsed_ms": None,
            "trace_rows": trace_rows,
            "metadata": {"run_id": run_id, "mode": "Single message", "trace_error": trace_error},
        }],
        summary=summary or None,
    )


def store_behavior_artifact(artifact: dict) -> pd.DataFrame:
    profile = get_behavior_profile(st.session_state.get("behavior_profile", "concise_helpfulness"))
    scores = score_run_artifact(artifact, profile=profile)
    st.session_state.last_behavior_artifact = artifact
    st.session_state.last_behavior_scores = scores
    st.session_state.modelArtifactsInvalidated = False
    history = list(st.session_state.get("behavior_run_history", []))
    run_id = str(artifact.get("run_id") or "")
    history = [item for item in history if str(item.get("run_id") or "") != run_id]
    # Scores only: retaining full artifacts here kept up to 12 multi-hundred-MB
    # dicts alive in session state.
    history.append({"run_id": run_id, "scores": scores})
    st.session_state.behavior_run_history = history[-12:]
    return scores


def prune_old_experiments() -> None:
    """Each new run dumps all previous unpinned runs (pin with the map's
    Keep button to preserve one), then the disk cap guards whatever remains."""
    deleted = prune_experiments_keep_latest()
    try:
        max_gb = float(st.session_state.get("experiments_max_gb", 20.0) or 0.0)
    except (TypeError, ValueError):
        max_gb = 20.0
    if max_gb > 0:
        deleted += prune_experiments(int(max_gb * 1024**3), keep_min=1)
    if deleted:
        history = st.session_state.get("map_batch_history") or []
        st.session_state.map_batch_history = [
            entry for entry in history
            if (isinstance(entry.get("artifact"), dict) and entry.get("artifact"))
            or (entry.get("artifact_path") and Path(str(entry["artifact_path"])).exists())
        ]
        st.session_state.map_batch_index = len(st.session_state.map_batch_history) - 1
        st.session_state.map_annotation_status = (
            f"Dumped {len(deleted)} previous run{'s' if len(deleted) != 1 else ''} (unpinned)."
        )
        log_send_event(
            "experiments_pruned",
            run_id=st.session_state.get("active_run_id"),
            prompt_count=len(deleted),
            backend_url=st.session_state.get("llama_url", ""),
            success=True,
        )


def persist_single_run_artifact(artifact: dict, steering_payload: dict | None = None) -> None:
    run_id = str(artifact.get("run_id") or "single")
    exp_dir = create_experiment_dir(run_id)
    write_run_artifact(exp_dir, artifact)
    report_path = write_run_report(exp_dir, artifact, steering_payload=steering_payload)
    st.session_state.last_report_path = str(report_path)
    st.session_state.last_artifact_path = str(exp_dir / "artifact.json")
    write_json(exp_dir / "summary.json", {
        "run_id": run_id,
        "mode": artifact.get("mode", "Single message"),
        "artifact_path": str(exp_dir / "artifact.json"),
        "report_path": str(report_path),
        **(artifact.get("summary", {}) if isinstance(artifact.get("summary"), dict) else {}),
    })


def latest_saved_behavior_artifact() -> dict:
    for row in latest_run_artifacts(limit=50):
        if row.get("mode") not in {"Single message", "Batch run"}:
            continue
        artifact_path = row.get("artifact_path")
        if not artifact_path:
            continue
        try:
            size = Path(artifact_path).stat().st_size
        except OSError:
            size = 0
        if size > AUTO_LOAD_ARTIFACT_MAX_BYTES:
            log_send_event(
                "artifact_autoload_skipped",
                run_id=row.get("run_id"),
                prompt_count=0,
                backend_url=st.session_state.get("llama_url", ""),
                success=False,
                artifact_path=artifact_path,
                artifact_size_bytes=size,
                reason="artifact exceeds automatic load limit",
            )
            continue
        try:
            loaded = load_run_artifact(artifact_path)
        except Exception:
            continue
        st.session_state.last_artifact_path = str(artifact_path)
        return loaded
    return {}


def latest_behavior_artifact() -> dict:
    if st.session_state.get("modelArtifactsInvalidated"):
        return {}
    artifact = st.session_state.get("last_behavior_artifact")
    if isinstance(artifact, dict) and artifact:
        return artifact
    result = st.session_state.get("last_batch_result") or st.session_state.get("last_fuzz_result")
    if isinstance(result, dict) and isinstance(result.get("artifact"), dict):
        return result["artifact"]
    return latest_saved_behavior_artifact()


def selected_direct_activation_steering_payload() -> tuple[dict | None, str | None]:
    try:
        return build_direct_activation_steering_payload(
            enabled=bool(st.session_state.get("direct_steering_enabled", True)),
            targets=str(st.session_state.get("direct_steering_targets") or ""),
            direction=str(st.session_state.get("direct_steering_direction") or "Toward"),
            strength=float(st.session_state.get("direct_steering_strength", DEFAULT_DIRECT_STEERING_STRENGTH)),
            token_scope=str(st.session_state.get("direct_steering_token_scope") or "all"),
        ), None
    except Exception as exc:
        return None, str(exc)


def _first_artifact_prompt_and_output(artifact: dict[str, Any]) -> tuple[str, str]:
    prompts = artifact.get("prompts") if isinstance(artifact.get("prompts"), list) else []
    for prompt in prompts:
        if isinstance(prompt, dict):
            return str(prompt.get("prompt") or ""), str(prompt.get("output") or "")
    return "", ""


def _seed_activation_patch_from_group(group: dict[str, Any], artifact: dict[str, Any]) -> dict[str, Any]:
    target = selected_activation_target_from_group(group)
    token_range = group.get("tokenRange")
    token_start = token_end = 0
    if isinstance(token_range, (list, tuple)) and len(token_range) == 2:
        try:
            token_start, token_end = int(token_range[0]), int(token_range[1])
        except (TypeError, ValueError):
            token_start = token_end = 0
    elif group.get("tokenIndex") is not None:
        token_start = token_end = int(group.get("tokenIndex"))
    node_range = target.get("node_range") or [target["node"], target["node"]]
    recipe = build_activation_patch_recipe(
        name=f"patch-{target['node_id']}",
        source_run_id=str(artifact.get("run_id") or ""),
        target_run_id="",
        layer=int(target["layer"]),
        token_start=token_start,
        token_end=token_end,
        mode=str(st.session_state.get("activation_patch_mode") or "zero"),
        strength=float(st.session_state.get("activation_patch_strength", 1.0)),
        node_start=int(node_range[0]),
        node_end=int(node_range[1]),
        model=active_model_label(),
    )
    st.session_state.loaded_activation_patch_recipe = recipe
    st.session_state.activation_patch_layer = int(target["layer"])
    st.session_state.activation_patch_token_start = token_start
    st.session_state.activation_patch_token_end = token_end
    st.session_state.activation_patch_node_start = int(node_range[0])
    st.session_state.activation_patch_node_end = int(node_range[1])
    prompt, _output = _first_artifact_prompt_and_output(artifact)
    if prompt and not st.session_state.get("activation_patch_prompt"):
        st.session_state.activation_patch_prompt = prompt
    return recipe


def chat_history_for_send(prompt: str) -> list[dict[str, str]]:
    history = []
    for msg in st.session_state.chat_messages[-10:]:
        role = str(msg.get("role", ""))
        content = str(msg.get("content", ""))
        if role in {"user", "assistant"} and content:
            history.append({"role": role, "content": content})
    if not history or history[-1].get("content") != prompt:
        history.append({"role": "user", "content": prompt})
    return history


def _uploaded_prompt_items(uploaded_files: list[Any]) -> list[Any]:
    items = []
    for uploaded in uploaded_files or []:
        data = uploaded.getvalue().decode("utf-8", errors="replace")
        name = str(getattr(uploaded, "name", ""))
        if name.endswith(".jsonl"):
            items.extend(load_jsonl(data))
        else:
            items.extend(load_txt(data))
    return items


def render_direct_activation_steering_panel(glass_info: dict | None, model_meta: dict | None, steer_tooltips: dict | None = None) -> None:
    ui.title_anchor("steer", "Steer")
    ui.section_header("Steer", "Configure hook-level activation deltas for the next local run.")
    selected_target = st.session_state.get("map_steering_selected_target")
    if isinstance(selected_target, dict) and not st.session_state.get("direct_steering_targets"):
        st.session_state.direct_steering_targets = str(selected_target.get("node_id") or "")

    st.session_state.direct_steering_enabled = _state_float("direct_steering_strength", 0.0) > 0

    if isinstance(selected_target, dict) and selected_target.get("node_id"):
        st.caption(
            "Map selection: "
            f"{selected_target.get('node_id')} | layer {selected_target.get('layer')} | "
            f"node {selected_target.get('node')} | activation {float(selected_target.get('activation_value') or 0.0):.3f}"
        )

    tag_rows = list_tags_for_model(model_meta)
    tag_options = [row["tag"] for row in tag_rows]
    if tag_options:
        selected_tags = st.multiselect("Tagged steering targets", tag_options, key="selected_tag_filter")
        tagged_nodes = resolve_tagged_nodes(model_meta, selected_tags)
        if tagged_nodes:
            tagged_count = len(tagged_nodes)
            st.dataframe(pd.DataFrame(tagged_nodes), width="stretch", hide_index=True)
            if tagged_count > MAX_DIRECT_ACTIVATION_STEERING_TARGETS:
                st.warning(
                    f"Tagged selection resolves to {tagged_count} nodes. "
                    f"Use at most {MAX_DIRECT_ACTIVATION_STEERING_TARGETS} direct steering targets."
                )
            if st.button(
                "Use tagged nodes",
                width="stretch",
                disabled=tagged_count > MAX_DIRECT_ACTIVATION_STEERING_TARGETS,
            ):
                st.session_state.direct_steering_targets = "\n".join(node["node_id"] for node in tagged_nodes)
                st.rerun()
    else:
        st.caption("Tagged steering targets: no saved tags for this model.")

    st.text_area(
        "Target Node IDs",
        key="direct_steering_targets",
        height=104,
        placeholder="L36-N175\nL40-N18",
        help=steer_help("direct_steering_targets", steer_tooltips),
    )
    st.caption(f"Target limit: {MAX_DIRECT_ACTIVATION_STEERING_TARGETS} nodes per request.")

    c1, c2, c3 = st.columns(3)
    with c1:
        direction_options = ["Toward", "Away"]
        ensure_widget_choice("direct_steering_direction", direction_options, "Toward")
        st.selectbox(
            "Direction",
            direction_options,
            key="direct_steering_direction",
            help=steer_help("direct_steering_direction", steer_tooltips),
        )
    with c2:
        previous_strength = _state_float("direct_steering_strength", DEFAULT_DIRECT_STEERING_STRENGTH)
        st.slider(
            "Direct steering strength",
            min_value=0.0,
            max_value=50.0,
            step=0.1,
            key="direct_steering_strength",
            help=steer_help("direct_steering_strength", steer_tooltips),
        )
        st.caption("Size strength against the node activation values on the map — deltas far below them have little effect.")
        if st.session_state.direct_steering_strength > 0:
            st.session_state.direct_steering_previous_strength = st.session_state.direct_steering_strength
            st.session_state.direct_steering_enabled = True
        else:
            if previous_strength > 0:
                st.session_state.direct_steering_previous_strength = previous_strength
            st.session_state.direct_steering_enabled = False
    with c3:
        scope_options = ["all", "prompt", "generated"]
        scope_labels = {"all": "All tokens", "prompt": "Prompt tokens", "generated": "Generated tokens"}
        ensure_widget_choice("direct_steering_token_scope", scope_options, "all")
        st.selectbox(
            "Token Scope",
            scope_options,
            key="direct_steering_token_scope",
            format_func=lambda value: scope_labels.get(value, value),
            help=steer_help("direct_steering_token_scope", steer_tooltips),
        )

    st.subheader("Resolved Target Preview")
    validation_errors: list[str] = []
    resolved_targets: list[dict] = []
    try:
        if str(st.session_state.get("direct_steering_targets") or "").strip():
            resolved_targets = parse_activation_node_ids(str(st.session_state.direct_steering_targets))
    except Exception as exc:
        validation_errors.append(str(exc))

    if resolved_targets:
        st.dataframe(pd.DataFrame(resolved_targets), width="stretch", hide_index=True)
    else:
        ui.empty_state("No target nodes", "Select a node in Map and click Use For Steering, or paste IDs like L36-N175, one per line.")

    st.subheader("Validation Errors")
    if validation_errors:
        for error in validation_errors:
            st.error(error)
    else:
        st.caption("No validation errors.")

    st.subheader("Effective request preview")
    try:
        preview_payload = build_direct_activation_steering_payload(
            enabled=True,
            targets=str(st.session_state.get("direct_steering_targets") or ""),
            direction=str(st.session_state.get("direct_steering_direction") or "Toward"),
            strength=float(st.session_state.get("direct_steering_strength", DEFAULT_DIRECT_STEERING_STRENGTH)),
            token_scope=str(st.session_state.get("direct_steering_token_scope") or "all"),
        )
        st.json(
            {
                "enabled_for_next_run": True,
                "target_count": len(preview_payload.get("targets", [])) if preview_payload else 0,
                "target_limit": MAX_DIRECT_ACTIVATION_STEERING_TARGETS,
                "direction": preview_payload.get("direction") if preview_payload else "",
                "effective_signed_strength": preview_payload.get("strength") if preview_payload else 0,
                "token_scope": preview_payload.get("token_scope") if preview_payload else "",
            },
            expanded=False,
        )
    except Exception as exc:
        st.warning(f"Could not build request preview: {exc}")

    render_activation_patch_panel(glass_info)


def render_activation_patch_panel(glass_info: dict | None) -> None:
    st.subheader("Activation Patch")
    if st.session_state.llama_status is None:
        st.caption("The server has not been checked yet: Settings > Refresh models shows whether it can patch activations.")
    else:
        st.caption(activation_patch_diagnostic(glass_info))
    source_artifact = latest_behavior_artifact()
    selected_target = st.session_state.get("map_steering_selected_target")
    if isinstance(selected_target, dict) and selected_target.get("node_id"):
        st.caption(
            "Selected node: "
            f"{selected_target.get('node_id')} | layer {selected_target.get('layer')} | "
            f"node range {selected_target.get('node_range')}"
        )

    prompt_default, baseline_output = _first_artifact_prompt_and_output(source_artifact)
    if prompt_default and not st.session_state.get("activation_patch_prompt"):
        st.session_state.activation_patch_prompt = prompt_default

    c1, c2, c3 = st.columns(3)
    with c1:
        patch_modes = ["zero", "scale", "add_delta", "replace", "blend"]
        ensure_widget_choice("activation_patch_mode", patch_modes, "zero")
        st.selectbox(
            "Patch mode",
            patch_modes,
            key="activation_patch_mode",
        )
        mode = str(st.session_state.get("activation_patch_mode") or "zero")
    with c2:
        st.number_input("Layer", min_value=0, step=1, key="activation_patch_layer")
    with c3:
        st.number_input("Strength", min_value=-4.0, max_value=4.0, step=0.05, key="activation_patch_strength")

    r1, r2, r3, r4 = st.columns(4)
    with r1:
        st.number_input("Token start", min_value=0, step=1, key="activation_patch_token_start")
    with r2:
        st.number_input("Token end", min_value=0, step=1, key="activation_patch_token_end")
    with r3:
        st.number_input("Node start", min_value=0, step=1, key="activation_patch_node_start")
    with r4:
        st.number_input("Node end", min_value=0, step=1, key="activation_patch_node_end")

    patch_prompt = st.text_area("Patched prompt", key="activation_patch_prompt", height=88)
    recipe = build_activation_patch_recipe(
        name=f"patch-{mode}-L{int(st.session_state.activation_patch_layer)}-N{int(st.session_state.activation_patch_node_start)}",
        source_run_id=str(source_artifact.get("run_id") or ""),
        target_run_id="",
        layer=int(st.session_state.activation_patch_layer),
        token_start=int(st.session_state.activation_patch_token_start),
        token_end=int(st.session_state.activation_patch_token_end),
        mode=str(mode),
        strength=float(st.session_state.activation_patch_strength),
        node_start=int(st.session_state.activation_patch_node_start),
        node_end=int(st.session_state.activation_patch_node_end),
        model=active_model_label(),
    )
    st.session_state.loaded_activation_patch_recipe = recipe
    source_for_payload = source_artifact if mode in {"replace", "blend"} else None
    # a recipe names the run it is compared with and the run it makes
    has_source_run = bool(recipe["source_run_id"])
    patched_run_id = new_run_id("patched")
    run_recipe = {**recipe, "target_run_id": patched_run_id, "patched_run_id": patched_run_id}

    if not has_source_run:
        st.info("Run a prompt first: a patched reply is compared with the latest run.")
    else:
        try:
            preview_payload = build_activation_patch_backend_payload(run_recipe, source_for_payload)
            st.json(preview_payload["glass_skull"]["activation_patch"], expanded=False)
        except Exception as exc:
            st.warning(f"Patch preview unavailable: {exc}")

    p1, p2 = st.columns(2)
    with p1:
        if st.button("Save patch recipe", width="stretch"):
            try:
                path = save_activation_patch_recipe(recipe)
                st.success(f"Saved recipe: {path}")
            except Exception as exc:
                st.error(f"Could not save patch recipe: {exc}")
    with p2:
        run_patch = st.button("Run patched generation", type="primary", width="stretch", disabled=not (patch_prompt.strip() and has_source_run))

    if run_patch:
        try:
            backend_url = st.session_state.llama_url
            current_info = get_glass_info(backend_url, model_alias=st.session_state.llama_model_alias)
            if not activation_patch_supported(current_info):
                raise RuntimeError(activation_patch_diagnostic(current_info))
            patch_payload = build_activation_patch_backend_payload(run_recipe, source_for_payload)
            patched_output = chat_completion(
                backend_url,
                patch_prompt,
                max_new_tokens=80,
                temperature=0.8,
                messages=[{"role": "user", "content": patch_prompt}],
                model_alias=st.session_state.llama_model_alias,
                activation_patch=patch_payload,
                activation_patch_supported=True,
                request_observer=lambda snapshot: record_last_sent_payload(snapshot, run_id=patched_run_id, prompt=patch_prompt, backend=CHAT_BACKEND_LOCAL),
            )
            comparison = compare_patch_outputs(
                baseline_run_id=str(source_artifact.get("run_id") or ""),
                patched_run_id=patched_run_id,
                baseline_output=baseline_output,
                patched_output=patched_output,
            )
            st.session_state.last_activation_patch_comparison = {
                **comparison,
                "recipe": run_recipe,
            }
            st.success(f"Patched generation complete: {patched_run_id}")
        except Exception as exc:
            st.error(f"Patched generation failed: {exc}")

    comparison = st.session_state.get("last_activation_patch_comparison")
    if isinstance(comparison, dict) and comparison:
        st.subheader("Compare patched vs baseline")
        st.caption(f"changed: {'yes' if comparison.get('changed') else 'no'} | length delta {comparison.get('length_delta', 0)}")
        out_cols = st.columns(2)
        with out_cols[0]:
            st.text_area("Baseline output", value=str(comparison.get("baseline_output") or ""), height=140, disabled=True)
        with out_cols[1]:
            st.text_area("Patched output", value=str(comparison.get("patched_output") or ""), height=140, disabled=True)


def _active_backend_url(chat_backend: str) -> str:
    return st.session_state.llama_url


def reset_map_selection_for_new_run() -> None:
    st.session_state.map_selected_prompt = None
    st.session_state.map_selected_batch = None
    st.session_state.map_selected_token = None
    st.session_state.map_selected_prompt_choice = "auto"
    st.session_state.map_selected_batch_choice = "auto"
    st.session_state.map_selected_token_choice = "all_prompt_tokens"
    st.session_state.map_token_selection_mode = "all_prompt_tokens"
    st.session_state.map_individual_token_colors = False


def _request_rerender_log(run_id: str, prompt_count: int, backend_url: str) -> None:
    st.session_state.send_rerender_pending = {
        "run_id": run_id,
        "prompt_count": prompt_count,
        "backend_url": backend_url,
    }
    log_send_event(
        "ui_rerender_requested",
        run_id=run_id,
        prompt_count=prompt_count,
        backend_url=backend_url,
        success=True,
    )


def log_completed_rerender_if_pending() -> None:
    pending = st.session_state.get("send_rerender_pending")
    if not isinstance(pending, dict) or not pending:
        return
    try:
        del st.session_state["send_rerender_pending"]
    except Exception:
        st.session_state.send_rerender_pending = {}
    log_send_event(
        "ui_rerender_complete",
        run_id=pending.get("run_id"),
        prompt_count=pending.get("prompt_count"),
        backend_url=pending.get("backend_url"),
        success=True,
    )


def batch_chat_messages(result: dict[str, Any], prompt_count: int) -> tuple[str, str, int]:
    records = result.get("records") if isinstance(result.get("records"), list) else []
    summary = result.get("summary") if isinstance(result.get("summary"), dict) else {}
    error_count = sum(1 for record in records if isinstance(record, dict) and record.get("error"))
    if not error_count:
        try:
            error_count = int(summary.get("error_count") or 0)
        except (TypeError, ValueError):
            error_count = 0

    user_message = f"Batch run: {prompt_count} prompt{'s' if prompt_count != 1 else ''}"
    lines = [
        f"Batch complete: {prompt_count - error_count}/{prompt_count} prompt{'s' if prompt_count != 1 else ''} succeeded."
    ]
    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            continue
        prompt = " ".join(str(record.get("prompt") or "").split())
        output = " ".join(str(record.get("output") or "").split())
        error = str(record.get("error") or "").strip()
        prompt_excerpt = prompt[:90] + ("..." if len(prompt) > 90 else "")
        if error:
            lines.append(f"{index}. {prompt_excerpt} -> ERROR: {error}")
        else:
            output_excerpt = output[:220] + ("..." if len(output) > 220 else "")
            lines.append(f"{index}. {prompt_excerpt} -> {output_excerpt or '(empty response)'}")
    return user_message, "\n".join(lines), error_count


def render_run_section(active_backend: str, summary: dict, local_glass_info: dict | None, local_steering_supported: bool, include_trace_vectors: bool) -> None:
    ui.section_header("Run", "Run one prompt or a batch through the configured local llama.cpp backend.")
    log_completed_rerender_if_pending()
    run_mode_col, steering_col = st.columns([2.2, 1])
    with run_mode_col:
        run_mode_options = ["Single message", "Batch run"]
        ensure_segmented_choice("active_run_mode", run_mode_options, "Single message")
        st.segmented_control("Mode", run_mode_options, key="active_run_mode")
        mode = st.session_state.active_run_mode
    with steering_col:
        sync_direct_steering_quick_toggle()
        st.toggle(
            "Direct steering",
            key="direct_steering_quick_toggle",
            on_change=handle_direct_steering_quick_toggle,
            help="Off sets direct steering strength to 0. On restores the previous nonzero strength.",
        )
    chat_backend = normalize_chat_backend(active_backend)
    c1, c2 = st.columns(2)
    with c1:
        max_new_tokens = st.slider("Max new tokens", min_value=8, max_value=512, step=8, key="max_new_tokens")
    with c2:
        temperature = st.slider("Temperature", min_value=0.01, max_value=1.5, step=0.05, key="temperature")
    st.caption(f"Active server URL: {_active_backend_url(chat_backend)}")

    auto_trace = st.toggle("Trace prompt", key="trace_prompt", help="Calls the patched /glass-skull/trace endpoint after generation.")
    steering_payload, steering_error = selected_direct_activation_steering_payload()
    if st.session_state.get("direct_steering_enabled") and steering_error:
        st.warning(steering_error)

    if mode == "Batch run":
        sync_batch_prompt_widget_state()
        ui.scroll_anchor("gs-prompts-anchor")
        pasted = st.text_area("Prompts, one per line", height=120, key="batch_pasted_prompts_widget", on_change=update_batch_prompts_from_widget)
        if pasted != st.session_state.get("batch_pasted_prompts"):
            st.session_state.batch_pasted_prompts = pasted
            st.session_state.batch_pasted_prompts_user_set = True
            st.session_state.batch_pasted_prompts_source = "user"
        uploaded_files = st.file_uploader("Batch prompt file", type=["txt", "jsonl"], accept_multiple_files=True)
        try:
            uploaded_items = _uploaded_prompt_items(uploaded_files)
        except Exception as exc:
            uploaded_items = []
            st.error(f"Could not parse uploaded prompt file: {exc}")
        prompt_items = batch_items_from_inputs(pasted_payload=pasted, repeat_prompt="", repeat_count=1, uploaded_items=uploaded_items)
        batch_prompt_count = len(prompt_items)
        st.caption(f"{batch_prompt_count} prompt{'s' if batch_prompt_count != 1 else ''} ready.")
        run_batch = st.button(f"Run {batch_prompt_count} prompts", type="primary", width="stretch", disabled=batch_prompt_count == 0)
    else:
        prompt_items = []
        run_batch = False

    if run_batch and mode == "Batch run":
        _run_batch(prompt_items, chat_backend, summary, auto_trace, max_new_tokens, temperature, include_trace_vectors, local_glass_info, local_steering_supported, steering_payload, steering_error)

    ui.scroll_anchor("gs-chat-anchor")
    chat_box = st.container(height=300, border=True)
    with chat_box:
        if not st.session_state.chat_messages:
            ui.empty_state("No messages yet", "Send a prompt to start a local run.")
        for msg in st.session_state.chat_messages[-8:]:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
                if msg.get("ts"):
                    st.caption(msg["ts"])

    if mode == "Single message":
        ui.scroll_anchor("gs-prompts-anchor")
        prompt = seeded_chat_input()
    else:
        prompt = None
    c_new, c_load = st.columns(2)
    with c_new:
        if st.button("New chat", width="stretch"):
            save_chat(st.session_state.chat_messages)
            st.session_state.chat_messages = []
            st.rerun()
    with c_load:
        if st.button("Load latest chat", width="stretch"):
            loaded = load_chat()
            if loaded:
                st.session_state.chat_messages = loaded
                st.rerun()
            st.warning("No saved chats found.")

    render_run_status()

    if mode == "Single message" and prompt is not None:
        _run_single_prompt(prompt, chat_backend, summary, auto_trace, max_new_tokens, temperature, include_trace_vectors, local_glass_info, local_steering_supported, steering_payload, steering_error)

    context = dashboard_context(str(mode), st.session_state.get("active_run_id"))
    st.caption(f"mode {context['mode']} | run {context['run_id']}")


def _run_single_prompt(
    prompt: str,
    chat_backend: str,
    summary: dict,
    auto_trace: bool,
    max_new_tokens: int,
    temperature: float,
    include_trace_vectors: bool,
    local_glass_info: dict | None,
    local_steering_supported: bool,
    steering_payload: dict | None,
    steering_error: str | None,
) -> None:
    prompt = prompt.strip()
    if not prompt:
        st.warning("Prompt is required.")
        return
    run_id = new_run_id("single")
    backend_url = _active_backend_url(chat_backend)
    started = time.perf_counter()
    st.session_state.active_run_id = run_id
    st.session_state.send_busy = True
    log_send_event("send_button_clicked", run_id=run_id, prompt_count=1, backend_url=backend_url, mode="Single message")
    log_send_event("single_prompt_detected", run_id=run_id, prompt_count=1, backend_url=backend_url, success=True)
    log_send_event("backend_selected", run_id=run_id, prompt_count=1, backend_url=backend_url, backend=chat_backend)
    st.session_state.chat_messages.append({"role": "user", "content": prompt, "ts": datetime.now().strftime("%H:%M:%S")})
    output = ""
    error = None
    trace_error = None
    trace_payload = None
    trace_plan = None
    map_error = None
    try:
        with st.status("Run status", expanded=True) as run_status:
            run_status.write("Generating response...")
            log_send_event("request_started", run_id=run_id, prompt_count=1, backend_url=backend_url, success=True)
            try:
                generation_glass_info = {}
                try:
                    generation_glass_info = get_glass_info(backend_url, model_alias=st.session_state.llama_model_alias)
                except Exception:
                    generation_glass_info = local_glass_info or {}
                steering_supported_for_run = direct_activation_steering_supported(generation_glass_info)
                if steering_payload is not None and not steering_payload.get("targets"):
                    steering_supported_for_run = True
                if st.session_state.get("direct_steering_enabled") and steering_payload is None:
                    raise ValueError(steering_error or "No steering payload is available.")
                output = chat_completion(
                    backend_url,
                    prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    messages=chat_history_for_send(prompt),
                    model_alias=st.session_state.llama_model_alias,
                    direct_activation_steering=steering_payload,
                    direct_activation_steering_supported=steering_supported_for_run,
                    request_observer=lambda snapshot: record_last_sent_payload(snapshot, run_id=run_id, prompt=prompt, backend=chat_backend),
                )
                elapsed_ms = (time.perf_counter() - started) * 1000
                log_send_event("request_completed", run_id=run_id, prompt_count=1, backend_url=backend_url, elapsed_ms=elapsed_ms, success=True)
                log_send_event("response_received", run_id=run_id, prompt_count=1, backend_url=backend_url, elapsed_ms=elapsed_ms, success=True)
                st.session_state.chat_messages.append({"role": "assistant", "content": output, "ts": datetime.now().strftime("%H:%M:%S")})
                try:
                    save_chat(st.session_state.chat_messages)
                except Exception as exc:
                    map_error = str(exc)
                    log_send_event("artifact_saved", run_id=run_id, prompt_count=1, backend_url=backend_url, success=False, exception=str(exc), traceback=traceback.format_exc())
                run_status.write("Response received.")
                run_status.update(label="Run status", state="complete")
            except Exception as exc:
                error = str(exc)
                log_send_event(
                    "request_completed",
                    run_id=run_id,
                    prompt_count=1,
                    backend_url=backend_url,
                    elapsed_ms=(time.perf_counter() - started) * 1000,
                    success=False,
                    exception=error,
                    traceback=traceback.format_exc(),
                )
                run_status.write(f"Generation failed: {error}")
                run_status.update(label="Run status", state="error")

            if error is None and auto_trace:
                run_status.write("Tracing prompt...")
                trace_started = time.perf_counter()
                log_send_event("trace_capture_started", run_id=run_id, prompt_count=1, backend_url=backend_url, success=True)
                try:
                    trace_plan = resolve_trace_plan(
                        backend_url,
                        st.session_state.llama_model_alias,
                        summary,
                        ui_model_path=st.session_state.llama_model_path,
                        backend_process_model_path=managed_backend_process_model_path(st.session_state.llama_server_bin),
                    )
                    if trace_plan.get("modelIdentityMismatch"):
                        raise RuntimeError(
                            "UI selected model does not match the running llama.cpp backend. "
                            f"{trace_plan.get('mismatchSummary')}. Restart llama.cpp with the selected GGUF before tracing."
                        )
                    trace_payload = trace_glass_prompt(
                        backend_url,
                        prompt,
                        model_alias=st.session_state.llama_model_alias,
                        layers=trace_plan["layers"],
                        streams=["resid_pre"],
                        max_new_tokens=max_new_tokens,
                        top_k=32,
                        with_pieces=True,
                        include_vectors=trace_vectors_supported(trace_plan.get("backend_info")) if isinstance(trace_plan.get("backend_info"), dict) else include_trace_vectors,
                    )
                    set_local_dashboard_trace(trace_payload, prompt, chat_backend, active_model_label())
                    log_send_event(
                        "trace_capture_completed",
                        run_id=run_id,
                        prompt_count=1,
                        backend_url=backend_url,
                        elapsed_ms=(time.perf_counter() - trace_started) * 1000,
                        success=True,
                    )
                    run_status.write("Trace captured.")
                except Exception as exc:
                    trace_error = str(exc)
                    log_send_event(
                        "trace_capture_completed",
                        run_id=run_id,
                        prompt_count=1,
                        backend_url=backend_url,
                        elapsed_ms=(time.perf_counter() - trace_started) * 1000,
                        success=False,
                        exception=trace_error,
                        traceback=traceback.format_exc(),
                    )
                    run_status.write(f"Trace unavailable: {exc}")

        # built from this run, not from local_dashboard_trace_meta: when a trace
        # fails or is off, that still describes the last prompt that had one
        dash_meta = {"prompt": prompt, "backend": chat_backend, "trace_model": active_model_label(), "run_id": run_id}
        if isinstance(trace_plan, dict):
            dash_meta["trace_layers"] = trace_plan.get("layers")
            dash_meta["trace_plan"] = trace_plan
            dash_meta["backend_info"] = trace_plan.get("backend_info") if isinstance(trace_plan.get("backend_info"), dict) else local_glass_info
        else:
            dash_meta["backend_info"] = local_glass_info
        try:
            artifact = single_trace_artifact_from_llama(trace_payload or {}, dash_meta, output=output, error=error, trace_error=trace_error)
            store_behavior_artifact(artifact)
            persist_single_run_artifact(artifact, steering_payload)
            if error is None:
                reset_map_selection_for_new_run()
                append_map_batch_history(
                    st.session_state,
                    artifact,
                    artifact_path=str(st.session_state.get("last_artifact_path") or ""),
                )
            prune_old_experiments()
            log_send_event("artifact_saved", run_id=run_id, prompt_count=1, backend_url=backend_url, success=True)
        except Exception as exc:
            map_error = str(exc)
            log_send_event("artifact_saved", run_id=run_id, prompt_count=1, backend_url=backend_url, success=False, exception=map_error, traceback=traceback.format_exc())
            st.warning(f"Map artifact unavailable: {map_error}")

        try:
            log_run(active_model_label(), "chat_generate", prompt, output=output, metadata={"backend": chat_backend, "run_id": run_id, "error": error, "trace_error": trace_error, "map_error": map_error})
        except Exception as exc:
            map_error = f"{map_error}; log: {exc}" if map_error else str(exc)
            log_send_event("artifact_saved", run_id=run_id, prompt_count=1, backend_url=backend_url, success=False, exception=str(exc), traceback=traceback.format_exc())
    finally:
        st.session_state.send_busy = False
        st.session_state.last_run_status = {
            "run_id": run_id,
            "mode": "Single message",
            "backend": chat_backend,
            "trace_captured": trace_payload is not None,
            "trace_error": trace_error,
            "generation_error": error,
            "map_error": map_error,
        }
        log_send_event("session_state_updated", run_id=run_id, prompt_count=1, backend_url=backend_url, success=error is None, elapsed_ms=(time.perf_counter() - started) * 1000)
        _request_rerender_log(run_id, 1, backend_url)
        st.rerun()


def _run_batch(
    prompt_items: list[Any],
    chat_backend: str,
    summary: dict,
    auto_trace: bool,
    max_new_tokens: int,
    temperature: float,
    include_trace_vectors: bool,
    local_glass_info: dict | None,
    local_steering_supported: bool,
    steering_payload: dict | None,
    steering_error: str | None,
) -> None:
    if not prompt_items:
        st.warning("Batch run needs at least one prompt.")
        return
    run_id = new_run_id("batch")
    backend_url = _active_backend_url(chat_backend)
    prompt_count = len(prompt_items)
    started = time.perf_counter()
    st.session_state.active_run_id = run_id
    st.session_state.send_busy = True
    log_send_event("send_button_clicked", run_id=run_id, prompt_count=prompt_count, backend_url=backend_url, mode="Batch run")
    log_send_event("batch_detected", run_id=run_id, prompt_count=prompt_count, backend_url=backend_url, success=True)
    log_send_event("prompts_parsed", run_id=run_id, prompt_count=prompt_count, backend_url=backend_url, success=True)
    log_send_event("backend_selected", run_id=run_id, prompt_count=prompt_count, backend_url=backend_url, backend=chat_backend)
    progress = st.progress(0)
    status = st.empty()
    trace_captured = False
    trace_error = None
    generation_error = None
    map_error = None

    def cb(i: int, total: int, current_prompt: str) -> None:
        progress.progress(i / max(total, 1))
        status.info(f"{i}/{total}: {current_prompt[:120]}")

    try:
        if steering_payload is None:
            raise ValueError(steering_error or "No steering payload is available.")
        trace_plan = resolve_trace_plan(
            backend_url,
            st.session_state.llama_model_alias,
            summary,
            ui_model_path=st.session_state.llama_model_path,
            backend_process_model_path=managed_backend_process_model_path(st.session_state.llama_server_bin),
        ) if auto_trace else {"layers": [0], "backend_info": local_glass_info}
        if auto_trace and trace_plan.get("modelIdentityMismatch"):
            raise RuntimeError(
                "UI selected model does not match the running llama.cpp backend. "
                f"{trace_plan.get('mismatchSummary')}. Restart llama.cpp with the selected GGUF before tracing."
            )
        batch_glass_info = trace_plan.get("backend_info") if isinstance(trace_plan.get("backend_info"), dict) else local_glass_info
        steering_supported_for_run = direct_activation_steering_supported(batch_glass_info)
        if steering_payload is not None and not steering_payload.get("targets"):
            steering_supported_for_run = True
        log_send_event("request_started", run_id=run_id, prompt_count=prompt_count, backend_url=backend_url, success=True)
        if auto_trace:
            log_send_event("trace_capture_started", run_id=run_id, prompt_count=prompt_count, backend_url=backend_url, success=True)
        result = run_fuzz_experiment(
            name=run_id,
            prompts=prompt_items,
            chat_backend="llama.cpp",
            trace_enabled=bool(auto_trace),
            llama_url=backend_url,
            llama_model_alias=st.session_state.llama_model_alias,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            layers=trace_plan["layers"],
            streams=["resid_pre"],
            top_k=32,
            include_vectors=trace_vectors_supported(trace_plan.get("backend_info")) if isinstance(trace_plan.get("backend_info"), dict) else include_trace_vectors,
            backend_info=trace_plan.get("backend_info") if isinstance(trace_plan.get("backend_info"), dict) else local_glass_info,
            run_id=run_id,
            mode="Batch run",
            direct_activation_steering=steering_payload,
            direct_activation_steering_supported=steering_supported_for_run,
            progress_callback=cb,
            request_observer=lambda snapshot: record_last_sent_payload(
                snapshot,
                run_id=run_id,
                prompt=str(snapshot.get("prompt") or ""),
                backend=chat_backend,
            ),
        )
        elapsed_ms = (time.perf_counter() - started) * 1000
        log_send_event("request_completed", run_id=run_id, prompt_count=prompt_count, backend_url=backend_url, elapsed_ms=elapsed_ms, success=True)
        if auto_trace:
            trace_success = bool(result["summary"].get("trace_supported"))
            log_send_event(
                "trace_capture_completed",
                run_id=run_id,
                prompt_count=prompt_count,
                backend_url=backend_url,
                elapsed_ms=elapsed_ms,
                success=trace_success,
                exception=None if trace_success else "No trace rows captured.",
            )
        log_send_event("response_received", run_id=run_id, prompt_count=prompt_count, backend_url=backend_url, elapsed_ms=elapsed_ms, success=True)

        user_message, assistant_message, error_count = batch_chat_messages(result, prompt_count)
        st.session_state.chat_messages.append({"role": "user", "content": user_message, "ts": datetime.now().strftime("%H:%M:%S")})
        st.session_state.chat_messages.append({"role": "assistant", "content": assistant_message, "ts": datetime.now().strftime("%H:%M:%S")})
        try:
            save_chat(st.session_state.chat_messages)
        except Exception as exc:
            map_error = str(exc)
            log_send_event("artifact_saved", run_id=run_id, prompt_count=prompt_count, backend_url=backend_url, success=False, exception=str(exc), traceback=traceback.format_exc())

        st.session_state.last_batch_result = result
        st.session_state.last_fuzz_result = result
        st.session_state.last_report_path = str(result["summary"].get("report_path") or "")
        st.session_state.last_artifact_path = str(result["summary"].get("artifact_path") or "")
        try:
            store_behavior_artifact(result["artifact"])
            if error_count < prompt_count:
                reset_map_selection_for_new_run()
                append_map_batch_history(
                    st.session_state,
                    result["artifact"],
                    artifact_path=str(st.session_state.get("last_artifact_path") or ""),
                )
            prune_old_experiments()
            log_send_event("artifact_saved", run_id=run_id, prompt_count=prompt_count, backend_url=backend_url, success=True)
        except Exception as exc:
            map_error = str(exc)
            log_send_event("artifact_saved", run_id=run_id, prompt_count=prompt_count, backend_url=backend_url, success=False, exception=map_error, traceback=traceback.format_exc())
            st.warning(f"Map artifact unavailable: {map_error}")
        if error_count:
            generation_error = f"{error_count}/{prompt_count} prompts failed. See batch chat details."
        trace_captured = bool(auto_trace and result["summary"].get("trace_supported"))
        trace_errors = [record["trace_error"] for record in result["records"] if record.get("trace_error")]
        if trace_errors:
            trace_error = f"{len(trace_errors)}/{prompt_count} prompts have no trace. {trace_errors[0]}"
        elif auto_trace and not trace_captured:
            trace_error = "No trace rows captured."
    except Exception as exc:
        generation_error = str(exc)
        log_send_event(
            "request_completed",
            run_id=run_id,
            prompt_count=prompt_count,
            backend_url=backend_url,
            elapsed_ms=(time.perf_counter() - started) * 1000,
            success=False,
            exception=generation_error,
            traceback=traceback.format_exc(),
        )
        st.error(generation_error)
    finally:
        try:
            progress.empty()
        except Exception:
            pass
        try:
            status.empty()
        except Exception:
            pass
        st.session_state.send_busy = False
        st.session_state.last_run_status = {
            "run_id": run_id,
            "mode": "Batch run",
            "backend": chat_backend,
            "trace_captured": trace_captured,
            "trace_error": trace_error,
            "generation_error": generation_error,
            "map_error": map_error,
        }
        log_send_event("session_state_updated", run_id=run_id, prompt_count=prompt_count, backend_url=backend_url, success=generation_error is None, elapsed_ms=(time.perf_counter() - started) * 1000)
        _request_rerender_log(run_id, prompt_count, backend_url)
        st.rerun()


_MAP_PAYLOAD_CACHE_LIMIT = 6


def _annotations_cache_stamp() -> float:
    try:
        return NODE_ANNOTATION_PATH.stat().st_mtime
    except OSError:
        return 0.0


def cached_map_payload_and_html(artifact: dict, summary: dict, height: int, **kwargs) -> tuple[dict, str]:
    """Memoize payload+HTML per artifact/settings so unrelated reruns skip the
    build entirely and the map iframe sees byte-identical HTML (no re-render)."""
    cache = st.session_state.setdefault("_map_payload_html_cache", {})
    key = (
        id(artifact),
        str(artifact.get("run_id") or ""),
        _annotations_cache_stamp(),
        json.dumps(summary, sort_keys=True, default=str),
        json.dumps(kwargs, sort_keys=True, default=str),
        int(height),
    )
    hit = cache.get(key)
    if hit is not None:
        return hit
    payload = build_activation_map_payload(artifact, summary, **kwargs)
    html = activation_map_html(payload, height=height)
    while len(cache) >= _MAP_PAYLOAD_CACHE_LIMIT:
        cache.pop(next(iter(cache)))
    cache[key] = (payload, html)
    return payload, html


def render_map_section(summary: dict, local_context: dict, local_glass_info: dict | None) -> None:
    ui.section_header("Map", "Visual representation of the latest local run artifact.")
    artifact = latest_behavior_artifact()
    if not artifact:
        ui.empty_state("No run artifact yet", "Run a single message or batch to populate the map.")
        return
    artifact_path = str(st.session_state.get("last_artifact_path") or "")
    if str(artifact.get("run_id") or "") not in artifact_path:
        artifact_path = ""
    seed_map_batch_history(st.session_state, artifact, artifact_path=artifact_path)
    nav = map_batch_navigation_state(st.session_state)
    selected_map_artifact = nav["artifact"] or artifact
    artifact = selected_map_artifact

    prompt_options = [prompt.get("prompt_id") for prompt in artifact.get("prompts", []) if prompt.get("prompt_id") is not None]
    batch_options = [str(prompt.get("batch_id") or f"batch-{prompt.get('prompt_id', index)}") for index, prompt in enumerate(artifact.get("prompts", []))]
    token_options = sorted({
        row.get("token_index", row.get("token_id"))
        for prompt in artifact.get("prompts", [])
        for row in prompt.get("trace_rows", [])
        if row.get("token_index", row.get("token_id")) is not None
    })
    map_cols = st.columns([1.2, 1, 1, 1, 1])
    with map_cols[0]:
        mode_options = ["auto", "single_prompt", "batch_overlay", "aggregate_heatmap", "compare_prompts"]
        ensure_widget_choice("map_visualization_mode", mode_options, "auto")
        st.selectbox(
            "Map mode",
            mode_options,
            key="map_visualization_mode",
            format_func=format_mode_label,
        )
    with map_cols[1]:
        prompt_choices = ["auto"] + [str(item) for item in prompt_options]
        current_prompt = "auto" if st.session_state.get("map_selected_prompt") is None else str(st.session_state.map_selected_prompt)
        ensure_widget_choice("map_selected_prompt_choice", prompt_choices, current_prompt)
        selected_prompt_text = st.selectbox("Prompt", prompt_choices, key="map_selected_prompt_choice")
        st.session_state.map_selected_prompt = None if selected_prompt_text == "auto" else selected_prompt_text
    with map_cols[2]:
        batch_choices = ["auto"] + batch_options
        current_batch = st.session_state.get("map_selected_batch") or "auto"
        ensure_widget_choice("map_selected_batch_choice", batch_choices, current_batch)
        selected_batch_text = st.selectbox("Batch", batch_choices, key="map_selected_batch_choice")
        st.session_state.map_selected_batch = selected_batch_text
        if selected_batch_text == "auto":
            st.session_state.map_selected_batch = None
    with map_cols[3]:
        token_labels = {
            "final_prompt_token": "Final token per prompt",
            "first_context_token": "First context token",
            "all_prompt_tokens": "All prompt tokens",
        }
        token_choices = list(token_labels) + [f"token:{item}" for item in token_options]
        current_token = (
            f"token:{st.session_state.map_selected_token}"
            if st.session_state.get("map_selected_token") is not None
            else str(st.session_state.get("map_token_selection_mode") or "all_prompt_tokens")
        )
        ensure_widget_choice("map_selected_token_choice", token_choices, current_token)
        selected_token_text = st.selectbox(
            "Token",
            token_choices,
            key="map_selected_token_choice",
            format_func=lambda value: token_labels.get(value, value.removeprefix("token:")),
        )
        if selected_token_text.startswith("token:"):
            st.session_state.map_selected_token = int(selected_token_text.removeprefix("token:"))
            st.session_state.map_token_selection_mode = "specific_token"
        else:
            st.session_state.map_selected_token = None
            st.session_state.map_token_selection_mode = selected_token_text
    with map_cols[4]:
        st.slider("Top K", min_value=1, max_value=32, step=1, key="map_top_k")

    settings_cols = st.columns([1, 1, 1, 1, 1, 1])
    with settings_cols[0]:
        st.slider("Background", min_value=0.0, max_value=1.0, step=0.05, key="map_background_opacity")
    with settings_cols[1]:
        st.slider("Edge threshold", min_value=0.0, max_value=1.0, step=0.05, key="map_edge_threshold")
    with settings_cols[2]:
        st.toggle("Aggregate heatmap", key="map_show_aggregate_heatmap")
    with settings_cols[3]:
        st.toggle("Secondary branches", key="map_show_secondary_branches")
    with settings_cols[4]:
        st.toggle("Individual tokens", key="map_individual_token_colors")
    with settings_cols[5]:
        st.toggle(
            "Rank layout",
            key="map_rank_layout",
            help="Order nodes in each layer by activation strength (strongest on top) instead of raw hidden-dimension index.",
        )

    ui.title_anchor("map_data_status", "Map Data Status")
    st.subheader("Map Data")
    nav_cols = st.columns([1, 2.2, 0.6, 1])
    with nav_cols[0]:
        if st.button("← Previous Batch", type="primary", width="stretch", disabled=not bool(nav["can_previous"])):
            move_map_batch_history(st.session_state, -1)
            st.rerun()
    with nav_cols[1]:
        batch_label = f"Batch {nav['index'] + 1} / {nav['total']}" if nav["total"] else "Batch 0 / 0"
        st.markdown(
            f"**{batch_label}**  \n"
            f"`{nav['timestamp']}` | run `{nav['short_run_id']}` | {nav['prompt_count_label']}  \n"
            f"{nav['first_prompt_excerpt']}"
        )
    with nav_cols[2]:
        entry_path = next(
            (str(entry.get("artifact_path") or "") for entry in st.session_state.get("map_batch_history", []) if str(entry.get("run_id") or "") == nav["run_id"]),
            "",
        )
        pin_dir = Path(entry_path).parent.name if entry_path else ""
        if pin_dir:
            is_pinned = pin_dir in load_pinned_runs()
            if st.button("Unpin" if is_pinned else "📌 Keep", width="stretch", help="Pinned runs are never deleted by the experiments disk cap."):
                toggle_pinned_run(pin_dir)
                st.rerun()
    with nav_cols[3]:
        if st.button("Next Batch →", type="primary", width="stretch", disabled=not bool(nav["can_next"])):
            move_map_batch_history(st.session_state, 1)
            st.rerun()

    artifact_summary = artifact.get("summary", {}) if isinstance(artifact.get("summary"), dict) else {}
    st.caption(
        " | ".join([
            f"run {artifact.get('run_id', 'latest')}",
            f"trace rows: {artifact_summary.get('trace_row_count', 0)}",
            f"unavailable: {artifact_summary.get('trace_unavailable_count', 0)}",
            f"trace supported: {'yes' if artifact_summary.get('trace_supported', False) else 'no'}",
        ])
    )
    map_payload_kwargs = {
        "local_model_context": local_context,
        "backend_info": local_glass_info,
        "ui_selected_model_path": st.session_state.llama_model_path,
        "ui_selected_model_name": active_model_label(),
        "backend_process_model_path": managed_backend_process_model_path(st.session_state.llama_server_bin),
        "active_model_fingerprint": st.session_state.get("activeModelFingerprint", ""),
        "visualization_mode": None if st.session_state.map_visualization_mode == "auto" else st.session_state.map_visualization_mode,
        "selected_prompt": st.session_state.map_selected_prompt,
        "selected_token": int(st.session_state.map_selected_token) if st.session_state.map_selected_token is not None else None,
        "token_selection_mode": st.session_state.map_token_selection_mode,
        "selected_batch": st.session_state.map_selected_batch,
        "selected_group": st.session_state.get("map_annotation_selected_group") or None,
        "top_k": int(st.session_state.map_top_k),
        "background_opacity": float(st.session_state.map_background_opacity),
        "edge_threshold": float(st.session_state.map_edge_threshold),
        "show_aggregate_heatmap": bool(st.session_state.map_show_aggregate_heatmap),
        "show_secondary_branches": bool(st.session_state.map_show_secondary_branches),
        "individual_token_colors": bool(st.session_state.map_individual_token_colors),
        "node_layout": "activation_rank" if st.session_state.get("map_rank_layout", True) else "dimension",
    }
    payload, map_html = cached_map_payload_and_html(selected_map_artifact, summary, 1920, **map_payload_kwargs)
    diagnostics = payload.get("diagnostics", {}) if isinstance(payload.get("diagnostics"), dict) else {}
    data_mode = str(payload.get("dataMode") or "unknown")
    st.caption(
        " | ".join([
            f"mode {format_mode_label(str(payload.get('visualizationMode') or 'auto'))}",
            f"data {data_mode}",
            f"layers {diagnostics.get('renderLayerCount', 0)}",
            f"vectors {'yes' if diagnostics.get('vectorsPresent') else 'no'}",
        ])
    )
    if int(artifact_summary.get("trace_row_count", 0) or 0) == 0 or int(artifact_summary.get("trace_unavailable_count", 0) or 0) > 0:
        st.warning("Activation map unavailable or partial: no activation summaries were captured for at least part of this run.")
    for warning in diagnostics.get("warnings", []) or []:
        st.warning(str(warning))
    if diagnostics.get("layerMismatchWarning"):
        st.warning(str(diagnostics["layerMismatchWarning"]))
    map_tab, comparer_tab = st.tabs(["Map", "Comparer"])
    with map_tab:
        map_selection = render_activation_map(payload, key=f"activation_map_{artifact.get('run_id', 'latest')}", height=1920, html=map_html)
        handle_map_component_selection(map_selection, payload.get("nodeGroups") if isinstance(payload.get("nodeGroups"), list) else [])
        render_node_annotation_inspector(payload, artifact)

        path_df = activation_path_df(artifact)
        with st.expander("Tables and diagnostics", expanded=False):
            available = path_df[path_df["trace_available"] != False] if not path_df.empty else pd.DataFrame()
            if available.empty:
                ui.empty_state("Activation map unavailable", "No activation summaries were captured for this run.")
            else:
                aggregate_options = ["prompt", "label", "all"]
                ensure_segmented_choice("map_aggregate_group", aggregate_options, "label")
                group = st.segmented_control("Aggregate", aggregate_options, key="map_aggregate_group")
                heat_df = batch_heatmap_df(artifact, group_by=group)
                plot_if_present(label_activation_heatmap(heat_df) if group == "label" else batch_activation_heatmap(heat_df), key_hint="map_heat")
                plot_if_present(dim_frequency_fig(dimension_frequency_df(artifact)), key_hint="dims")
    with comparer_tab:
        if len(prompt_options) < 2:
            ui.empty_state("Comparer unavailable", "Run a batch with at least two prompts to compare prompt activations.")
        else:
            compare_choices = [str(item) for item in prompt_options]
            compare_a_default = st.session_state.get("map_compare_prompt_a") if st.session_state.get("map_compare_prompt_a") in compare_choices else compare_choices[0]
            compare_cols = st.columns([1, 1, 1, 1])
            with compare_cols[0]:
                ensure_widget_choice("map_compare_prompt_a_widget", compare_choices, compare_a_default)
                compare_prompt_a = st.selectbox(
                    "Prompt A",
                    compare_choices,
                    key="map_compare_prompt_a_widget",
                )
            st.session_state.map_compare_prompt_a = compare_prompt_a
            compare_b_choices = [item for item in compare_choices if item != compare_prompt_a]
            compare_b_default = st.session_state.get("map_compare_prompt_b") if st.session_state.get("map_compare_prompt_b") in compare_b_choices else compare_b_choices[0]
            if compare_b_default not in compare_b_choices:
                compare_b_default = compare_b_choices[0]
            with compare_cols[1]:
                ensure_widget_choice("map_compare_prompt_b_widget", compare_b_choices, compare_b_default)
                compare_prompt_b = st.selectbox(
                    "Prompt B",
                    compare_b_choices,
                    key="map_compare_prompt_b_widget",
                )
            st.session_state.map_compare_prompt_b = compare_prompt_b
            with compare_cols[2]:
                st.toggle(
                    "Hide shared nodes",
                    key="map_compare_hide_common",
                    help="Remove nodes that fire for both prompts so only the differences remain. Turn off to show overlap nodes again.",
                )
                st.caption("Same batch artifact only. Cross-batch comparison is intentionally out of scope for this view.")
            with compare_cols[3]:
                compare_activation_threshold = st.slider(
                    "Neuron threshold",
                    min_value=0.0,
                    max_value=1.0,
                    step=0.01,
                    key="map_compare_activation_threshold",
                    help="Normalized activation threshold for red and purple unique-neuron markers. Common neurons are hidden unless they are on the main path or meet this threshold.",
                )
            compare_payload_kwargs = {
                **map_payload_kwargs,
                "visualization_mode": "compare_prompts",
                "selected_prompt": compare_prompt_a,
                "compare_prompt": compare_prompt_b,
                "compare_activation_threshold": compare_activation_threshold,
                "compare_hide_common": bool(st.session_state.get("map_compare_hide_common", True)),
                "selected_batch": None,
                "selected_group": None,
                "show_aggregate_heatmap": False,
            }
            compare_payload, compare_html = cached_map_payload_and_html(selected_map_artifact, summary, 1920, **compare_payload_kwargs)
            compare_data = compare_payload.get("comparePrompts") if isinstance(compare_payload.get("comparePrompts"), dict) else {}
            if compare_data.get("unavailableReason"):
                st.warning(str(compare_data["unavailableReason"]))
            counts = compare_data.get("counts") if isinstance(compare_data.get("counts"), dict) else {}
            st.caption(
                " | ".join([
                    f"Prompt A {compare_prompt_a}",
                    f"Prompt B {compare_prompt_b}",
                    f"A-only {counts.get('uniqueToA', 0)}",
                    f"B-only {counts.get('uniqueToB', 0)}",
                    f"minor A {counts.get('minorUniqueToA', 0)}",
                    f"minor B {counts.get('minorUniqueToB', 0)}",
                    f"overlap {counts.get('overlap', 0)}",
                ])
            )
            compare_selection = render_activation_map(compare_payload, key=f"activation_compare_{artifact.get('run_id', 'latest')}_{compare_prompt_a}_{compare_prompt_b}", height=1920, html=compare_html)
            handle_map_component_selection(compare_selection, compare_payload.get("nodeGroups") if isinstance(compare_payload.get("nodeGroups"), list) else [])


def render_reports_section() -> None:
    ui.section_header("Reports", "Automatic local Markdown reports for recent runs.")
    report_rows = latest_reports(limit=25)
    latest_path = st.session_state.get("last_report_path") or (report_rows[0]["path"] if report_rows else "")
    st.subheader("Latest automatic report")
    if latest_path and Path(latest_path).exists():
        st.markdown(Path(latest_path).read_text(encoding="utf-8"))
        artifact_path = Path(latest_path).parent / "artifact.json"
        st.caption(f"Report path: {report_path_for_artifact(artifact_path)}")
    else:
        ui.empty_state("No reports yet", "Run a prompt or batch to create the first automatic report.")
    st.subheader("Recent local reports")
    if report_rows:
        st.dataframe(pd.DataFrame(report_rows), width="stretch", hide_index=True)
    else:
        st.caption("No report files under data/experiments.")


def _router_model_items(status) -> list[dict[str, Any]]:
    if status is None:
        return []
    items = getattr(status, "model_items", None) or []
    if items:
        return _usable_router_model_items(items)
    return _usable_router_model_items([{"id": model} for model in getattr(status, "models", []) or [] if model])


def _router_model_id(item: dict[str, Any]) -> str:
    return str(item.get("id") or item.get("model") or item.get("name") or "").strip()


def _router_model_is_placeholder(model_id: str) -> bool:
    return model_id.strip().lower() in {"default", "local"}


def _usable_router_model_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    usable = []
    for item in items:
        if not isinstance(item, dict):
            continue
        model_id = _router_model_id(item)
        if model_id and not _router_model_is_placeholder(model_id):
            usable.append(item)
    return usable


def cache_router_model_items(state, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    usable = _usable_router_model_items(items)
    if usable:
        state["router_model_items"] = usable
    return usable


def cached_router_model_items(state) -> list[dict[str, Any]]:
    return _usable_router_model_items(state.get("router_model_items") or [])


def ensure_router_model_alias_from_items(items: list[dict[str, Any]]) -> str:
    usable = _usable_router_model_items(items)
    current_alias = str(st.session_state.get("llama_model_alias") or "").strip()
    option_ids = {_router_model_id(item) for item in usable}
    preferred_alias = select_router_model_id(usable)
    if preferred_alias and (not current_alias or current_alias not in option_ids):
        st.session_state.llama_model_alias = preferred_alias
        st.session_state.router_model_selector_sync_alias = preferred_alias
        return preferred_alias
    return current_alias


def refresh_router_model_cache() -> list[dict[str, Any]]:
    items = list_model_items(st.session_state.llama_url, timeout=ROUTER_MODEL_REFRESH_TIMEOUT)
    usable = cache_router_model_items(st.session_state, items)
    ensure_router_model_alias_from_items(usable)
    return usable


def auto_refresh_router_models_on_launch() -> None:
    current_url = str(st.session_state.get("llama_url") or "").strip()
    if (
        st.session_state.get("router_models_auto_refreshed")
        and st.session_state.get("router_models_refreshed_url") == current_url
    ):
        return
    st.session_state.router_models_auto_refreshed = True
    st.session_state.router_models_refreshed_url = current_url
    try:
        model_items = refresh_router_model_cache()
        if model_items:
            st.session_state.server_check_status = f"Model list: {len(model_items)} router models cached."
    except Exception as exc:
        st.session_state.server_check_status = f"Model list refresh failed: {exc}"


def router_model_dropdown_items() -> list[dict[str, Any]]:
    status_model_items = _router_model_items(st.session_state.llama_status)
    if status_model_items:
        cache_router_model_items(st.session_state, status_model_items)
    model_items = status_model_items or cached_router_model_items(st.session_state)
    ensure_router_model_alias_from_items(model_items)
    return model_items


def _router_model_selector_state(model_items: list[dict[str, Any]]) -> tuple[dict[str, str], list[str], str, int]:
    labels = {_router_model_id(item): _router_model_label(item) for item in model_items}
    option_ids = list(labels)
    current_alias = str(st.session_state.get("llama_model_alias") or "").strip()
    current_index = option_ids.index(current_alias) if current_alias in option_ids else 0
    return labels, option_ids, current_alias, current_index


def _sync_router_model_selector_keys(option_ids: list[str], current_alias: str, widget_key: str) -> None:
    if not option_ids:
        return
    pending_alias = str(st.session_state.get("router_model_selector_sync_alias") or "").strip()
    if pending_alias in option_ids:
        for key in ROUTER_MODEL_SELECTOR_KEYS:
            st.session_state[key] = pending_alias
        st.session_state.router_model_selector_sync_alias = ""
        return
    default_alias = current_alias if current_alias in option_ids else option_ids[0]
    ensure_widget_choice(widget_key, option_ids, default_alias)


def _router_model_status(item: dict[str, Any]) -> str:
    status = item.get("status")
    if isinstance(status, dict):
        return str(status.get("value") or "").strip()
    return str(status or "").strip()


def _router_model_label(item: dict[str, Any]) -> str:
    model_id = _router_model_id(item)
    status = _router_model_status(item)
    return f"{model_id} ({status})" if status else model_id


def _backend_info_model_path(info: dict | None) -> str:
    if not isinstance(info, dict):
        return ""
    model = info.get("model") if isinstance(info.get("model"), dict) else {}
    for source in (model, info):
        for key in ("path", "model_path", "modelPath"):
            value = source.get(key)
            if value:
                return str(value)
    return ""


def apply_router_model_selection(selected_model_alias: str) -> None:
    selected_info = get_glass_info(st.session_state.llama_url, model_alias=selected_model_alias, timeout=300.0)
    next_model_path = _backend_info_model_path(selected_info)
    st.session_state.llama_model_alias = selected_model_alias
    st.session_state.llama_model_path = next_model_path
    # clear for the new model here: left to the next run, it would also clear the status read below
    invalidate_model_dependent_state(st.session_state, next_model_path, selected_model_alias)
    st.session_state.llama_status = check_server(st.session_state.llama_url, model_alias=selected_model_alias, timeout=10.0)
    invalidate_live_model_dependent_state(st.session_state, st.session_state.llama_status.glass_info)
    cache_router_model_items(st.session_state, _router_model_items(st.session_state.llama_status))
    st.session_state.router_model_selector_sync_alias = selected_model_alias


def change_router_model(selected_model_alias: str) -> None:
    """Load the model picked in either dropdown, then rerun. Only call this
    from the Command Deck, above the page's other widgets: a new model resets
    session keys that the map's widgets own once they are on the page."""
    try:
        with st.spinner("Loading model metadata..."):
            apply_router_model_selection(selected_model_alias)
        st.session_state.router_model_error = ""
        st.session_state.settings_status = "Model changed. Cached backend info and trace artifacts were cleared."
    except Exception as exc:
        # put both dropdowns back on the model in use: left on the one that
        # failed, every rerun would ask the server for it again without end
        st.session_state.router_model_selector_sync_alias = st.session_state.llama_model_alias
        st.session_state.router_model_error = f"Could not switch to {selected_model_alias}: {exc}"
        st.session_state.settings_status = st.session_state.router_model_error
    st.rerun()


def render_command_deck_model_selector() -> None:
    model_items = router_model_dropdown_items()
    selector_cols = st.columns([2.4, 1.6])
    with selector_cols[0]:
        if model_items:
            labels, option_ids, current_alias, _ = _router_model_selector_state(model_items)
            pending_alias = st.session_state.router_model_pending_alias
            st.session_state.router_model_pending_alias = ""
            if pending_alias in option_ids and pending_alias != current_alias:
                change_router_model(pending_alias)
            _sync_router_model_selector_keys(option_ids, current_alias, "command_deck_model_selector")
            selected_model_alias = st.selectbox("Active model", option_ids, format_func=lambda value: labels.get(value, value), key="command_deck_model_selector")
            if selected_model_alias != current_alias:
                change_router_model(selected_model_alias)
            if st.session_state.router_model_error:
                st.error(st.session_state.router_model_error)
        else:
            st.caption("Model list unavailable. Use Settings > Refresh models.")
    with selector_cols[1]:
        st.caption(f"Server: {st.session_state.llama_url}")
        if model_items:
            st.caption(f"Cached router models: {len(model_items)}")


def _graft_layer_count(model_meta: dict | None, glass_info: dict | None) -> int:
    # /glass-skull/info reports the depth at the TOP level ("layers"), not on
    # the "model" sub-object. The server outranks GGUF-derived model_meta:
    # meta describes whatever llama_model_path pointed at, which can be a
    # previously selected model. Returns 0 when no source knows the depth —
    # callers must refuse to build rather than guess; the old silent
    # 32-layer fallback built a 40-layer model's concepts at layers 12-22
    # instead of 16-28, and early-layer steering changes output without
    # expressing the concept.
    info = glass_info or {}
    for source in (info, (info.get("model") or {}), model_meta or {}):
        for key in ("layerCount", "layer_count", "n_layer", "layers"):
            value = source.get(key)
            if isinstance(value, bool) or isinstance(value, list):
                continue
            try:
                value = int(value or 0)
            except (TypeError, ValueError):
                value = 0
            if value > 0:
                return value
    return 0


def _fetch_graft_glass_info() -> dict:
    """Live /glass-skull/info for the active alias. Session-held server
    status is None on a fresh session and stale after restarts, so the graft
    tab asks the server at the moment the depth or width actually matters.
    Generous timeout: the router may need to load the model first."""
    try:
        with st.spinner("Asking the server about the model (it may have to load it first)..."):
            info = get_glass_info(
                st.session_state.llama_url,
                model_alias=st.session_state.llama_model_alias or None,
                timeout=300.0,
            )
        return info if isinstance(info, dict) else {}
    except Exception:
        return {}


def _graft_concept_model_error(concept: dict, active_hidden_size: int) -> str:
    """Concept vectors are model-specific: dimension indices from one model are
    meaningless (or out of range) on another. Catch this client-side instead of
    letting the server 400."""
    concept_model = str(concept.get("model") or "").strip()
    active_model = str(active_model_label() or "").strip()
    if concept_model and active_model and concept_model != active_model:
        return (
            f"Concept '{concept.get('name')}' was built on model '{concept_model}' but "
            f"'{active_model}' is active. Switch back to '{concept_model}' or rebuild the concept."
        )
    concept_hidden = int((concept.get("summary_stats") or {}).get("hidden_size") or 0)
    if concept_hidden and active_hidden_size and concept_hidden != active_hidden_size:
        return (
            f"Concept '{concept.get('name')}' has hidden size {concept_hidden} but the active "
            f"model has {active_hidden_size}. Rebuild the concept on the active model."
        )
    return ""


def _load_graft_saved_run_into_state(run: dict[str, Any]) -> None:
    st.session_state.graft_last_run = run
    concept_id = str(run.get("concept_id") or "")
    st.session_state.graft_last_concept_id = concept_id
    st.session_state.graft_selected_concept_pending = concept_id
    prompts = [
        str(result.get("prompt") or "")
        for result in (run.get("results") or [])
        if isinstance(result, dict) and str(result.get("prompt") or "").strip()
    ]
    st.session_state.graft_target_prompts_pending = "\n".join(prompts)
    st.session_state.graft_mode_pending = str(run.get("steering_mode") or "difference")
    st.session_state.graft_strength_mult_pending = float(run.get("strength_multiplier") or 1.0)
    st.session_state.graft_run_scope_override = str(run.get("token_scope") or "")
    st.session_state.graft_run_scope_override_concept_id = concept_id


def _graft_slider_strength(value: Any) -> float:
    """Autotune steps down past what the strength sliders hold, and pins keep
    what it settled on; a slider given a value outside its range is an error."""
    return max(GRAFT_STRENGTH_MIN, min(GRAFT_STRENGTH_MAX, float(value)))


def _apply_graft_pending_controls() -> None:
    pending_targets = {
        "graft_selected_concept_pending": "graft_selected_concept",
        "graft_target_prompts_pending": "graft_target_prompts",
        "graft_mode_pending": "graft_mode",
        "graft_strength_mult_pending": "graft_strength_mult",
    }
    for pending_key, target_key in pending_targets.items():
        if pending_key in st.session_state:
            st.session_state[target_key] = st.session_state.pop(pending_key)
    st.session_state.graft_strength_mult = _graft_slider_strength(st.session_state.graft_strength_mult)


def _default_graft_pin_title(run: dict[str, Any]) -> str:
    label = str(run.get("concept_label") or "Graft run").strip() or "Graft run"
    created = str(run.get("created_at") or "").replace("T", " ")[:16]
    return f"{label} {created}".strip()


def _graft_run_editor_marker(run: dict[str, Any]) -> str:
    return f"{run.get('id') or ''}|{run.get('updated_at') or ''}"


def _sync_graft_current_pin_editor(run: dict[str, Any]) -> None:
    marker = _graft_run_editor_marker(run)
    if st.session_state.get("graft_pin_editor_run_id") == marker:
        return
    st.session_state.graft_pin_editor_run_id = marker
    st.session_state.graft_pin_title = str(run.get("title") or _default_graft_pin_title(run))
    st.session_state.graft_pin_notes = str(run.get("notes") or "")


def _sync_graft_saved_pin_editor(run_id: str) -> dict[str, Any] | None:
    if not run_id:
        return None
    try:
        run = load_run(run_id)
    except Exception as exc:
        st.warning(f"Could not load saved pin: {exc}")
        return None
    marker = _graft_run_editor_marker(run)
    if st.session_state.get("graft_saved_pin_editor_id") != marker:
        st.session_state.graft_saved_pin_editor_id = marker
        st.session_state.graft_saved_pin_title = str(run.get("title") or _default_graft_pin_title(run))
        st.session_state.graft_saved_pin_notes = str(run.get("notes") or "")
    return run


def _reset_graft_pin_editors() -> None:
    st.session_state.graft_pin_editor_run_id = ""
    st.session_state.graft_saved_pin_editor_id = ""


def _render_graft_saved_pins_section(run: dict[str, Any] | None) -> None:
    st.subheader("Saved pins")
    if isinstance(run, dict):
        _sync_graft_current_pin_editor(run)
        current_cols = st.columns([1.5, 2.5, 1])
        with current_cols[0]:
            st.text_input("Current pin title", key="graft_pin_title")
        with current_cols[1]:
            st.text_area("Current pin notes", key="graft_pin_notes", height=72)
        with current_cols[2]:
            st.caption("Current run")
            label = "Update pin" if run.get("saved") else "Save pin"
            if st.button(label, width="stretch", key="graft_save_pin"):
                try:
                    updated = save_run_pin(
                        str(run["id"]),
                        title=str(st.session_state.get("graft_pin_title") or ""),
                        notes=str(st.session_state.get("graft_pin_notes") or ""),
                    )
                except Exception as exc:
                    st.error(f"Could not save pin: {exc}")
                else:
                    st.session_state.graft_last_run = updated
                    st.session_state.graft_status = "Saved pin."
                    _reset_graft_pin_editors()
                    st.rerun()

    saved_runs = list_saved_runs()
    if not saved_runs:
        st.caption("No saved pins yet.")
        return

    saved_ids = [str(item["id"]) for item in saved_runs]
    saved_labels = {
        str(item["id"]): (
            f"{item.get('title') or item.get('concept_label') or item['id']} "
            f"({item.get('concept_label') or 'unknown concept'}, {str(item.get('updated_at') or item.get('created_at') or '')[:10]})"
        )
        for item in saved_runs
    }
    ensure_widget_choice("graft_selected_saved_pin", saved_ids, saved_ids[0])
    selected_id = st.selectbox(
        "Saved pin",
        saved_ids,
        format_func=lambda value: saved_labels.get(value, value),
        key="graft_selected_saved_pin",
    )
    selected_run = _sync_graft_saved_pin_editor(str(selected_id))
    if not selected_run:
        return
    st.caption(
        " | ".join([
            f"updated: {str(selected_run.get('updated_at') or selected_run.get('created_at') or '')[:19].replace('T', ' ')}",
            f"concept: {selected_run.get('concept_label') or 'unknown'}",
            f"mode: {MODE_LABELS.get(selected_run.get('steering_mode'), selected_run.get('steering_mode', ''))}",
            f"scope: {SCOPE_LABELS.get(selected_run.get('token_scope'), selected_run.get('token_scope', ''))}",
            f"strength x{float(selected_run.get('strength_multiplier') or 1.0):.2f}",
        ])
    )
    edit_cols = st.columns([1.5, 2.5])
    with edit_cols[0]:
        st.text_input("Saved pin title", key="graft_saved_pin_title")
    with edit_cols[1]:
        st.text_area("Saved pin notes", key="graft_saved_pin_notes", height=72)
    action_cols = st.columns(3)
    with action_cols[0]:
        if st.button("View + Load", width="stretch", key="graft_load_saved_pin"):
            _load_graft_saved_run_into_state(selected_run)
            st.rerun()
    with action_cols[1]:
        if st.button("Update selected", width="stretch", key="graft_update_saved_pin"):
            try:
                updated = save_run_pin(
                    str(selected_run["id"]),
                    title=str(st.session_state.get("graft_saved_pin_title") or ""),
                    notes=str(st.session_state.get("graft_saved_pin_notes") or ""),
                )
            except Exception as exc:
                st.error(f"Could not update saved pin: {exc}")
            else:
                if isinstance(run, dict) and run.get("id") == updated.get("id"):
                    st.session_state.graft_last_run = updated
                _reset_graft_pin_editors()
                st.rerun()
    with action_cols[2]:
        if st.button("Unsave", width="stretch", key="graft_unsave_pin"):
            try:
                updated = unsave_run(str(selected_run["id"]))
            except Exception as exc:
                st.error(f"Could not unsave pin: {exc}")
            else:
                if isinstance(run, dict) and run.get("id") == updated.get("id"):
                    st.session_state.graft_last_run = updated
                st.session_state.graft_status = (
                    "Unsaved pin and released its concept (no other pins reference it)."
                    if updated.get("released_concept_id") else "Unsaved pin."
                )
                _reset_graft_pin_editors()
                st.rerun()


def _run_graft_steering(concept_id: str, mode: str, scope: str, strength_mult: float, active_hidden_size: int = 0, auto_tune: bool = False) -> None:
    prompts = [line.strip() for line in str(st.session_state.get("graft_target_prompts") or "").splitlines() if line.strip()]
    if not prompts:
        st.session_state.graft_status = "Enter at least one target prompt."
        return
    if not concept_id:
        st.session_state.graft_status = "Build or select a concept first."
        return
    try:
        concept = load_concept(concept_id)
    except Exception as exc:
        st.session_state.graft_status = f"Could not load concept: {exc}"
        return
    if active_hidden_size <= 0:
        # fresh sessions have no cached width, which would silently skip the
        # mismatch guard; ask the server before steering with a concept
        active_hidden_size = int(_fetch_graft_glass_info().get("embedding_width") or 0)
    mismatch = _graft_concept_model_error(concept, active_hidden_size)
    if mismatch:
        st.session_state.graft_status = mismatch
        return
    with st.status("Grafting...", expanded=True) as status:
        try:
            run = run_steering(
                st.session_state.llama_url,
                concept,
                prompts,
                mode,
                token_scope=scope,
                strength_multiplier=strength_mult,
                model_alias=st.session_state.llama_model_alias or None,
                max_new_tokens=int(st.session_state.get("max_new_tokens", 80) or 80),
                progress=status.write,
                auto_tune=auto_tune,
            )
        except Exception as exc:
            st.session_state.graft_status = f"Steering run failed: {exc}"
            status.update(label="Graft failed", state="error")
            return
        status.update(label="Graft complete", state="complete")
    st.session_state.graft_last_run = run
    st.session_state.graft_last_concept_id = concept_id
    st.session_state.graft_status = ""


def render_micro_help() -> None:
    with st.expander("❓ How to use this tab", expanded=False):
        st.markdown(
            "**Micro is the prompt → map → steer loop at single-node resolution.**\n\n"
            "1. **Run** — send a single message or a batch (one prompt per line) with tracing on. "
            "Tracing captures each layer's input activations (`resid_pre`) for every prompt token.\n"
            "2. **Map** — the canvas shows the strongest activation nodes per layer (rank layout puts the "
            "strongest on top). Hover for details. **Ctrl/Cmd+click** or **Shift+drag** multi-selects nodes "
            "and auto-fills the Steer target list (replaces it). **Right-click** a node to copy its ID, tag it, "
            "or append it to steering. Escape clears the highlight. Use the Comparer sub-tab to see which nodes "
            "fire for one prompt but not another (shared nodes are hidden by default).\n"
            "3. **Steer** — targets are `L<layer>-N<node>` IDs (up to 64). Direction Toward adds the strength "
            "to those dimensions, Away subtracts it. **Size strength against the activation values shown on the "
            "map** — values far below them do nothing. Token scope picks which tokens get steered.\n"
            "4. **Run again** — the next run applies your steering; compare the output and map, then adjust.\n\n"
            "Housekeeping: **each new run dumps all previous runs** unless pinned — use **📌 Keep** in the map's "
            "batch navigation to preserve one. Node tags are permanent and survive pruning."
        )


def render_graft_help() -> None:
    with st.expander("❓ How to use this tab", expanded=False):
        st.markdown(
            "**Graft steers with whole concepts instead of individual nodes.** You teach it a concept by "
            "contrast, then apply that concept to unrelated prompts.\n\n"
            "1. **Build concept** — enter prompt pairs, one pair per line across the two boxes. The positive "
            "line contains the concept, the matched negative line is the same prompt without it. "
            "**Put the concept instruction at the START and make both lines END with identical words** "
            "(e.g. positive `Sarcastically explain why the sky is blue.`, negative `Explain why the sky is "
            "blue.`). The delta is sampled at the final prompt token, so identical endings cancel "
            "word-identity noise and isolate the concept — ending every positive with the same instruction "
            "word teaches the vector that *word* instead of the mood. More pairs with varied subjects and "
            "varied instruction phrasings = a cleaner concept. Label it and build.\n"
            "2. **Target prompts** — the *new, unrelated* prompts you want the concept applied to, one per line. "
            "These are not steered yet — the run generates both a plain baseline and a steered response for each.\n"
            "3. **Run steering** — pick a concept (it must match the active model), a mode "
            "(difference = apply the concept, inverse = push away from it, blends = weaker/stronger), and "
            "**strength — the main driver** (x0.8 - x1.4 is the usual coherent window; x1.0 targets ~6% of "
            "the model's own activation magnitude). Scope is set on the concept at build time and applied "
            "automatically; the tweak buttons can override it per run. **Generation only** weaves the concept "
            "subtly into an otherwise normal answer; **Prompt + generation** is the full tone takeover. Run.\n"
            "4. **Results** — baseline vs steered side by side, with a change score and degradation flags.\n"
            "5. **Map** — which prompts moved most.\n"
            "6. **Tweaks** — **Autotune** reruns from your current strength and steps down automatically until "
            "output quality stabilizes; Invert / scope / Reset rerun instantly. If output quality drops, use "
            "Autotune; if the effect is too subtle, raise the strength slider and run again.\n\n"
            "Building a new concept dumps previous unkept ones (**Keep concept** protects a concept). Unsaved steering "
            "runs are pruned by later runs; **Saved pins** preserve specific results with local titles and notes. "
            "Pins and kept concepts are one unit: saving a pin keeps its concept, unsaving the last pin for a concept "
            "releases the concept, and releasing a concept unsaves every pin that references it."
        )


def render_activation_graft_section(model_meta: dict | None, local_glass_info: dict | None) -> None:
    ui.title_anchor("activation_graft", "Activation Graft")
    ui.section_header("Activation Graft", "Contrast prompt pairs into a concept vector, then graft it onto new prompts. Separate from the node-mapping workflow.")
    _apply_graft_pending_controls()
    render_graft_help()
    if st.session_state.get("graft_status"):
        st.info(st.session_state.graft_status)

    st.subheader("1 · Build concept")
    pair_cols = st.columns(2)
    with pair_cols[0]:
        st.text_area("Positive prompts (one per line)", key="graft_positive_prompts", height=110, placeholder="Sarcastically explain why the sky is blue.\nWith dry sarcasm, describe how WiFi works.")
    with pair_cols[1]:
        st.text_area("Negative prompts (line-matched)", key="graft_negative_prompts", height=110, placeholder="Explain why the sky is blue.\nDescribe how WiFi works.")
    build_cols = st.columns([2, 1.2, 1])
    with build_cols[0]:
        st.text_input("Concept label", key="graft_concept_label", placeholder="sarcasm")
    with build_cols[1]:
        scope_ids = list(SCOPE_LABELS)
        ensure_widget_choice("graft_scope", scope_ids, "generated")
        st.selectbox(
            "Scope",
            scope_ids,
            format_func=lambda value: SCOPE_LABELS.get(value, value),
            key="graft_scope",
            help="Which tokens get steered when this concept is applied. Stored with the concept and used automatically at run time. Generation only = subtle, keeps the answer's frame; Prompt + generation = full tone takeover. If steering seems inert, switch to Prompt + generation or raise strength.",
        )
    with build_cols[2]:
        build_clicked = st.button("Build concept", width="stretch", type="primary")
    if build_clicked:
        try:
            pairs = parse_prompt_pairs(st.session_state.graft_positive_prompts, st.session_state.graft_negative_prompts)
        except ValueError as exc:
            st.error(str(exc))
        else:
            # depth comes from the server at click time; session-held status
            # goes stale across restarts and once built concepts on the wrong
            # layer band (see _graft_layer_count)
            layer_count = _graft_layer_count(model_meta, _fetch_graft_glass_info() or local_glass_info)
            if layer_count <= 0:
                st.error(
                    "Could not read the model's layer count from the server, so the build was stopped: "
                    "a guessed depth grafts the concept onto the wrong layers and it never expresses. "
                    "Check the server connection (Settings > Refresh models) and build again."
                )
            else:
                with st.status("Building concept...", expanded=True) as status:
                    try:
                        concept = build_concept(
                            st.session_state.llama_url,
                            st.session_state.graft_concept_label or "concept",
                            pairs,
                            layer_count,
                            model_alias=st.session_state.llama_model_alias or None,
                            model_label=active_model_label(),
                            token_scope=str(st.session_state.get("graft_scope") or "generated"),
                            progress=status.write,
                        )
                    except Exception as exc:
                        status.update(label="Concept build failed", state="error")
                        st.error(f"Concept build failed: {exc}")
                        concept = None
                    else:
                        status.update(label="Concept ready", state="complete")
                if concept:
                    st.session_state.graft_last_concept_id = concept["id"]

    concepts = list_concepts()
    if st.session_state.get("graft_last_concept_id"):
        built = next((item for item in concepts if item["id"] == st.session_state.graft_last_concept_id), None)
        if built:
            stats = built.get("summary_stats", {})
            try:
                sample = load_concept(built["id"]).get("sample_response", "")
            except Exception:
                sample = ""
            if sample:
                st.markdown(f"**Actual response (first positive prompt):** {sample}")
            st.caption(
                " | ".join([
                    f"label: {built['name']}",
                    f"pairs: {stats.get('pair_count', 0)}",
                    f"model: {built.get('model') or 'unknown'}",
                    f"layers: {stats.get('layer_count', 0)} ({stats.get('layer_strategy', '')})",
                    f"hidden size: {stats.get('hidden_size', 0)}",
                    f"vector norm: {float(stats.get('mean_norm') or 0):.2f}",
                    f"scope: {SCOPE_LABELS.get(built.get('token_scope') or 'all', built.get('token_scope') or 'all')}",
                    "extraction: " + ("chat-template aligned" if stats.get("template_aligned") else "raw prompt"),
                    "status: ready",
                ])
            )

    st.subheader("2 · Target prompts")
    st.text_area("Target prompts (one per line)", key="graft_target_prompts", height=110, placeholder="explain DNS cache poisoning\nwrite a short customer support email")

    st.subheader("3 · Run steering")
    if not concepts:
        ui.empty_state("No concepts yet", "Build a concept above to enable steering.")
        _render_graft_saved_pins_section(None)
        return
    concept_ids = [item["id"] for item in concepts]
    concept_labels = {
        item["id"]: ("Kept " if item.get("pinned") else "") + f"{item['name']} ({item.get('model') or 'unknown model'}, {item['created_at'][:10]})"
        for item in concepts
    }
    pinned_lookup = {item["id"]: bool(item.get("pinned")) for item in concepts}
    active_hidden_size = int(
        (model_meta or {}).get("hiddenSize")
        or (local_glass_info or {}).get("embedding_width")
        or 0
    )
    st.caption("Keep concept · Concept · Steering mode · Run")
    run_cols = st.columns([0.7, 2.4, 1.4, 1])
    ensure_widget_choice("graft_selected_concept", concept_ids, st.session_state.get("graft_last_concept_id") or concept_ids[0])
    scope_lookup = {item["id"]: str(item.get("token_scope") or "all") for item in concepts}
    with run_cols[0]:
        current_selection = st.session_state.get("graft_selected_concept") or concept_ids[0]
        is_pinned = pinned_lookup.get(current_selection, False)
        if st.button("Release concept" if is_pinned else "Keep concept", width="stretch", key="graft_pin_concept",
                     help="Kept concepts survive new builds; unkept ones are dumped each time you build a new one. "
                          "Keeps and saved pins are one unit: saving a pin keeps its concept, and releasing a concept also unsaves every pin that references it."):
            if is_pinned:
                released = release_concept(current_selection)
                count = len(released["unsaved_run_ids"])
                st.session_state.graft_status = (
                    f"Released concept and unsaved {count} linked pin(s)." if count else "Released concept."
                )
            else:
                keep_pinned_concept(current_selection)
                st.session_state.graft_status = ""
            st.rerun()
    with run_cols[1]:
        selected_concept = st.selectbox("Concept", concept_ids, format_func=lambda value: concept_labels.get(value, value), key="graft_selected_concept", label_visibility="collapsed")
    with run_cols[2]:
        mode_ids = list(MODE_LABELS)
        ensure_widget_choice("graft_mode", mode_ids, "difference")
        mode = st.selectbox("Steering", mode_ids, format_func=lambda value: MODE_LABELS.get(value, value), key="graft_mode", label_visibility="collapsed")
    with run_cols[3]:
        run_clicked = st.button("Run", width="stretch", type="primary", key="graft_run")
    scope = scope_lookup.get(selected_concept, "all")
    scope_source = "from concept"
    override_concept = st.session_state.get("graft_run_scope_override_concept_id")
    override_scope = st.session_state.get("graft_run_scope_override")
    if override_concept == selected_concept and override_scope:
        scope = str(st.session_state.graft_run_scope_override)
        scope_source = "from loaded pin"
    elif override_scope:
        st.session_state.graft_run_scope_override = ""
        st.session_state.graft_run_scope_override_concept_id = ""
    st.caption(f"Scope ({scope_source}): {SCOPE_LABELS.get(scope, scope)}")
    strength_mult = st.slider(
        "Strength",
        min_value=GRAFT_STRENGTH_MIN,
        max_value=GRAFT_STRENGTH_MAX,
        step=0.05,
        key="graft_strength_mult",
        help="Scales the learned concept vector before it is applied. Start near x1.0; lower values make the effect subtler, while higher values make it stronger and may reduce output quality.",
    )
    st.caption("Start near x1.0 and adjust gradually. Use Autotune if output quality drops.")
    if run_clicked:
        _run_graft_steering(selected_concept, mode, scope, float(strength_mult), active_hidden_size=active_hidden_size)
        st.session_state.graft_run_scope_override = ""
        st.session_state.graft_run_scope_override_concept_id = ""
        latest = st.session_state.get("graft_last_run")
        if isinstance(latest, dict) and latest.get("auto_tuned"):
            st.session_state.graft_strength_mult_pending = float(latest["strength_multiplier"])

    run = st.session_state.get("graft_last_run")
    if not isinstance(run, dict):
        _render_graft_saved_pins_section(None)
        return

    st.subheader("4 · Results")
    strength_note = f"strength x{run['strength_multiplier']:.2f}"
    if run.get("auto_tuned"):
        strength_note += f" (auto-tuned down from x{run.get('requested_multiplier', 1.0):.2f} after the first output degraded)"
    st.caption(
        f"concept: {run['concept_label']} | mode: {MODE_LABELS.get(run['steering_mode'], run['steering_mode'])} | "
        f"scope: {SCOPE_LABELS.get(run['token_scope'], run['token_scope'])} | {strength_note} | "
        f"targets: {run['target_count']} | vector coverage: {run['norm_coverage']:.0%}"
    )
    for result in run["results"]:
        st.markdown(f"**{result['prompt']}**")
        side = st.columns(2)
        with side[0]:
            st.caption("Baseline")
            st.write(result["baseline"] or "(empty)")
        with side[1]:
            st.caption("Steered")
            st.write(result["steered"] or "(empty)")
        flags = ", ".join(result["degradation"]) if result["degradation"] else "none"
        st.caption(f"{result['verdict']} | change {result['change_score']:.0%} | degradation: {flags}")

    st.subheader("5 · Map")
    map_df = pd.DataFrame([
        {"prompt": (r["prompt"][:60] + "...") if len(r["prompt"]) > 60 else r["prompt"], "change": r["change_score"]}
        for r in run["results"]
    ])
    if not map_df.empty:
        import plotly.express as px
        fig = px.bar(map_df.sort_values("change"), x="change", y="prompt", orientation="h",
                     title=f"Output change per prompt — {run['concept_label']}", range_x=[0, 1])
        plot_if_present(fig, key_hint="graft_map")
    changed = [r for r in run["results"] if r["change_score"] >= 0.02]
    degraded = [r for r in run["results"] if r["degradation"]]
    direction = "strengthened" if float(run["strength_multiplier"]) * (1 if run["steering_mode"] != "inverse" else -1) > 0 else "inverted/weakened"
    st.caption(
        f"Concept {direction}. {len(changed)}/{len(run['results'])} prompts changed"
        + (f"; degradation on {len(degraded)}" if degraded else "; no obvious degradation")
        + (f". Most affected: {max(run['results'], key=lambda r: r['change_score'])['prompt'][:50]}" if changed else ".")
    )

    st.subheader("6 · Tweaks")
    tweak_cols = st.columns(5)
    tweaks = [
        ("Autotune", lambda m, s, x: (m, s, x), True),
        ("Invert", lambda m, s, x: ("inverse" if m != "inverse" else "difference", s, x), False),
        ("Generation only", lambda m, s, x: (m, "generated", x), False),
        ("Prompt + generation", lambda m, s, x: (m, "all", x), False),
        ("Reset", lambda m, s, x: ("difference", scope_lookup.get(str(run.get("concept_id") or ""), "all"), 1.0), False),
    ]
    for col, (label, adjust, tune) in zip(tweak_cols, tweaks):
        with col:
            help_text = "Rerun from the current strength, stepping down automatically until output stops degrading." if tune else None
            if st.button(label, key=f"graft_tweak_{label}", width="stretch", help=help_text):
                new_mode, new_scope, new_mult = adjust(run["steering_mode"], run["token_scope"], float(run["strength_multiplier"]))
                new_mult = _graft_slider_strength(new_mult)
                _run_graft_steering(
                    run["concept_id"] or st.session_state.get("graft_last_concept_id", ""),
                    new_mode, new_scope, new_mult, active_hidden_size=active_hidden_size, auto_tune=tune,
                )
                latest = st.session_state.get("graft_last_run")
                # sync the strength slider (widget-owned key: set via pending)
                st.session_state.graft_strength_mult_pending = float(
                    (latest or {}).get("strength_multiplier", new_mult) if isinstance(latest, dict) else new_mult
                )
                st.rerun()

    _render_graft_saved_pins_section(run)


def _graft_chat_settings(concept: dict[str, Any]) -> dict[str, Any]:
    """Mode/scope/strength to apply a concept in chat: the newest saved pin
    for the concept carries live-tested values (autotuned strength, chosen
    scope); without one, fall back to the graft tab's own defaults."""
    concept_id = str(concept.get("id") or "")
    pin = latest_saved_run_for_concept(concept_id)
    if pin and str(pin.get("steering_mode") or "") in MODE_LABELS:
        return {
            "mode": str(pin["steering_mode"]),
            "scope": str(pin.get("token_scope") or concept.get("token_scope") or "all"),
            "strength": float(pin.get("strength_multiplier") or 1.0),
            "source": f"saved pin “{pin.get('title') or pin.get('concept_label') or pin.get('id')}”",
        }
    return {
        "mode": "difference",
        "scope": str(concept.get("token_scope") or "all"),
        "strength": 1.0,
        "source": "graft defaults",
    }


# Chat replies get their own generation budget instead of the micro tab's
# max_new_tokens (default 80 truncates mid-sentence): short-story sized,
# roughly 3 paragraphs. History window is sized to match the longer replies.
GRAFT_CHAT_MAX_NEW_TOKENS = 512
GRAFT_CHAT_HISTORY_MESSAGES = 24


def _graft_chat_steering_plan(concept_id: str, strength_override: float | None) -> dict[str, Any]:
    """Resolve the payload chat applies for a concept: pin/default settings
    with the temporary slider override, guarded against wrong-model concepts.
    Returns {payload, label, settings, error}; error is set on failure."""
    try:
        concept = load_concept(concept_id)
    except Exception as exc:
        return {"error": f"Could not load graft: {exc}"}
    # fresh sessions have no cached width; ask the server so a
    # wrong-model concept is blocked instead of 400ing mid-chat
    active_hidden_size = int(_fetch_graft_glass_info().get("embedding_width") or 0)
    mismatch = _graft_concept_model_error(concept, active_hidden_size)
    if mismatch:
        return {"error": mismatch}
    settings = _graft_chat_settings(concept)
    # the chat slider overrides strength per request; the pin and graft
    # defaults are never written back
    if strength_override is not None:
        settings = {**settings, "strength": float(strength_override)}
    try:
        payload = steering_payload_from_concept(
            concept,
            settings["mode"],
            token_scope=settings["scope"],
            strength_multiplier=settings["strength"],
        )["payload"]
    except Exception as exc:
        return {"error": f"Could not build graft payload: {exc}"}
    return {
        "payload": payload,
        "label": str(concept.get("name") or concept_id),
        "settings": settings,
        "error": "",
    }


def _send_graft_chat_message(prompt: str, concept_id: str, strength_override: float | None = None) -> None:
    prompt = prompt.strip()
    if not prompt:
        st.session_state.graft_chat_status = "Type a message first."
        return
    steering_payload = None
    graft_label = ""
    if concept_id and concept_id != "none":
        plan = _graft_chat_steering_plan(concept_id, strength_override)
        if plan["error"]:
            st.session_state.graft_chat_status = plan["error"]
            return
        steering_payload = plan["payload"]
        graft_label = plan["label"]
    st.session_state.graft_chat_messages.append(
        {"role": "user", "content": prompt, "ts": datetime.now().strftime("%H:%M:%S")}
    )
    try:
        with st.spinner("Generating..."):
            output = chat_completion(
                st.session_state.llama_url,
                prompt,
                max_new_tokens=GRAFT_CHAT_MAX_NEW_TOKENS,
                temperature=float(st.session_state.get("temperature", 0.8) or 0.8),
                messages=st.session_state.graft_chat_messages[-GRAFT_CHAT_HISTORY_MESSAGES:],
                model_alias=st.session_state.llama_model_alias or None,
                direct_activation_steering=steering_payload,
                direct_activation_steering_supported=steering_payload is not None,
            )
    except Exception as exc:
        st.session_state.graft_chat_status = f"Generation failed: {exc}"
        return
    st.session_state.graft_chat_messages.append({
        "role": "assistant",
        "content": output or "(empty)",
        "ts": datetime.now().strftime("%H:%M:%S"),
        "graft": graft_label,
    })
    st.session_state.graft_chat_status = ""


def _run_graft_chat_benchmark(
    entry: dict[str, Any],
    concept_id: str,
    strength_override: float | None,
    max_questions: int = BENCHMARK_MAX_QUESTIONS,
    baseline: bool = False,
) -> None:
    steering_payload = None
    graft_label = ""
    applied = None
    has_concept = bool(concept_id and concept_id != "none")
    if has_concept and not baseline:
        plan = _graft_chat_steering_plan(concept_id, strength_override)
        if plan["error"]:
            st.session_state.graft_chat_status = plan["error"]
            return
        steering_payload = plan["payload"]
        graft_label = plan["label"]
        applied = plan["settings"]
    try:
        items = load_benchmark(entry["path"])
    except Exception as exc:
        st.session_state.graft_chat_status = f"Could not load benchmark: {exc}"
        return
    if not items:
        st.session_state.graft_chat_status = "Benchmark file has no readable question/answer items."
        return
    title = entry.get("title") or entry["name"]
    with st.status(f"Benchmark: {title}", expanded=True) as status:
        try:
            result = run_benchmark(
                st.session_state.llama_url,
                items,
                model_alias=st.session_state.llama_model_alias or None,
                steering_payload=steering_payload,
                max_questions=max(1, int(max_questions)),
                progress=status.write,
            )
        except Exception as exc:
            st.session_state.graft_chat_status = f"Benchmark failed: {exc}"
            status.update(label="Benchmark failed", state="error")
            return
        status.update(label="Benchmark complete", state="complete")
    grade_line = f"{result['correct']}/{result['asked']} correct ({result['score']:.0%})"
    scope_note = f"{result['asked']} of {result['total']} questions" if result["asked"] < result["total"] else f"all {result['total']} questions"
    saved_note = " No graft loaded, so the grade was not saved to a concept."
    if has_concept:
        # baseline runs are saved on the selected graft too, marked as
        # baseline, so steered and unsteered grades sit side by side
        note = {
            "benchmark": title,
            "score": result["score"],
            "correct": result["correct"],
            "asked": result["asked"],
            "total": result["total"],
            "mode": applied["mode"] if applied else "baseline",
            "scope": applied["scope"] if applied else "",
            "strength": applied["strength"] if applied else 0.0,
            "model": active_model_label(),
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        try:
            append_concept_benchmark(concept_id, note)
            saved_note = " Baseline grade saved as a note on the graft." if baseline else " Grade saved as a note on the graft."
        except Exception as exc:
            saved_note = f" Could not save the grade to the graft: {exc}"
    if applied:
        graft_note = f"graft: {graft_label}, strength x{applied['strength']:.2f}"
    elif has_concept:
        graft_note = "baseline — graft ignored"
    else:
        graft_note = "graft: none"
    st.session_state.graft_chat_messages.append({
        "role": "benchmark",
        "content": f"📊 **{title}** — {grade_line} ({scope_note}, {graft_note}).{saved_note}",
        "ts": datetime.now().strftime("%H:%M:%S"),
    })
    st.session_state.graft_chat_status = ""


def _render_graft_chat_benchmark_picker(concept_id: str, strength_override: float | None) -> None:
    st.markdown("**Run a benchmark**")
    try:
        available = list_benchmarks()
    except Exception as exc:
        st.caption(f"Could not scan for benchmarks: {exc}")
        return
    if not available:
        st.caption("No benchmark files found. Drop .json / .jsonl / .csv files with question + answer fields anywhere under tests/.")
        return
    names = [entry.get("title") or entry["name"] for entry in available]
    ensure_widget_choice("graft_chat_benchmark", names, names[0])
    chosen = st.selectbox("Benchmark", names, key="graft_chat_benchmark")
    entry = next(item for item in available if (item.get("title") or item["name"]) == chosen)
    questions = st.number_input(
        "Questions to run",
        min_value=1,
        step=1,
        value=min(entry["items"], BENCHMARK_MAX_QUESTIONS),
        key="graft_chat_benchmark_count",
        help="One request per question at temperature 0; large counts take proportionally long.",
    )
    has_concept = bool(concept_id and concept_id != "none")
    baseline = False
    if has_concept:
        baseline = st.checkbox(
            "Run baseline (without the graft)",
            key="graft_chat_benchmark_baseline",
            help="Runs the plain model instead of applying the loaded graft. The grade is still saved on the graft, marked as baseline, for comparison.",
        )
    run_count = min(int(questions), entry["items"])
    if not has_concept:
        graft_note = "no graft loaded — the grade will only appear here"
    elif baseline:
        graft_note = "baseline (graft ignored); the grade is saved on the graft as a baseline note"
    else:
        graft_note = "with the current graft; the grade is saved as a note on it"
    st.caption(f"Runs {run_count} of {entry['items']} question(s) at temperature 0, {graft_note}.")
    if st.button("Run benchmark", key="graft_chat_run_benchmark", type="primary", width="stretch"):
        _run_graft_chat_benchmark(entry, concept_id, strength_override, max_questions=run_count, baseline=baseline)
        st.rerun()


def render_graft_chat_section(model_meta: dict | None, local_glass_info: dict | None) -> None:
    ui.title_anchor("graft_chat", "Chat")
    ui.section_header("Chat", "Talk to the local model with a saved activation graft applied to every reply, or plain with none.")

    concepts = list_concepts()
    options = ["none"] + [item["id"] for item in concepts]
    labels = {"none": "No graft (plain chat)"}
    labels.update({
        item["id"]: f"{item['name']} ({item.get('model') or 'unknown model'}, {item['created_at'][:10]})"
        for item in concepts
    })
    ensure_widget_choice("graft_chat_concept", options, "none")
    selected = st.selectbox(
        "Activation graft",
        options,
        format_func=lambda value: labels.get(value, value),
        key="graft_chat_concept",
        help="Saved graft concepts from the Activation Graft tab. The selected concept is applied as steering to every reply; its strength/mode/scope come from its newest saved pin, or the graft defaults if it has none.",
    )

    summary = next((item for item in concepts if item["id"] == selected), None)
    strength_override = None
    if summary:
        settings = _graft_chat_settings(summary)
        # seed the temporary slider from the graft's own strength whenever the
        # selection changes or the widget was cleaned up (tab switch); the
        # slider value itself is session-only and never written anywhere
        if (
            st.session_state.get("graft_chat_strength_seeded_for") != selected
            or "graft_chat_strength" not in st.session_state
        ):
            st.session_state.graft_chat_strength_seeded_for = selected
            st.session_state.graft_chat_strength = _graft_slider_strength(settings["strength"])
        strength_override = float(st.session_state.graft_chat_strength)
        if abs(strength_override - settings["strength"]) > 1e-9:
            strength_note = (
                f"strength x{strength_override:.2f} — temporary, {settings['source']} stays x{settings['strength']:.2f}"
            )
        else:
            strength_note = f"strength x{strength_override:.2f}, from {settings['source']}"
        active_hidden_size = int(
            (model_meta or {}).get("hiddenSize")
            or (local_glass_info or {}).get("embedding_width")
            or 0
        )
        mismatch = _graft_concept_model_error(summary, active_hidden_size)
        if mismatch:
            st.error(f"🧬 Graft loaded but NOT applicable: {mismatch}")
        else:
            st.success(
                f"🧬 **Graft loaded: {summary['name']}** — every reply is steered "
                f"({MODE_LABELS.get(settings['mode'], settings['mode'])}, "
                f"{SCOPE_LABELS.get(settings['scope'], settings['scope'])}, "
                f"{strength_note})."
            )
        grades = summary.get("benchmark_results") or []
        if grades:
            st.caption("Benchmark notes: " + " · ".join(
                f"{note.get('benchmark')} {float(note.get('score') or 0.0):.0%} ("
                + ("baseline" if note.get("mode") == "baseline" else f"x{float(note.get('strength') or 0.0):.2f}")
                + f", {str(note.get('created_at') or '')[:10]})"
                for note in grades[-3:][::-1]
            ))
    else:
        st.info("No graft loaded — replies come from the unmodified model.")

    if st.session_state.get("graft_chat_status"):
        st.warning(st.session_state.graft_chat_status)

    chat_box = st.container(height=420, border=True)
    with chat_box:
        if not st.session_state.graft_chat_messages:
            ui.empty_state("No messages yet", "Pick a graft (or none) and send a message.")
        for msg in st.session_state.graft_chat_messages:
            # benchmark rows are display-only: chat_completion only forwards
            # user/assistant roles, so they never enter the model context
            role = "assistant" if msg["role"] == "benchmark" else msg["role"]
            avatar = "📊" if msg["role"] == "benchmark" else None
            with st.chat_message(role, avatar=avatar):
                st.write(msg["content"])
                if msg["role"] == "assistant":
                    st.caption(f"{msg.get('ts', '')} · graft: {msg.get('graft') or 'none'}".strip(" ·"))
                elif msg.get("ts"):
                    st.caption(msg["ts"])

    input_cols = st.columns([0.6, 5.4], vertical_alignment="center")
    with input_cols[0]:
        with st.popover("➕", help="Run a benchmark from tests/ against the current graft", width="stretch"):
            _render_graft_chat_benchmark_picker(selected, strength_override)
    with input_cols[1]:
        with st.form("graft_chat_form", clear_on_submit=True):
            form_cols = st.columns([5, 1])
            with form_cols[0]:
                chat_prompt = st.text_input("Message", key="graft_chat_prompt_text", label_visibility="collapsed", placeholder="Send a message...")
            with form_cols[1]:
                send_clicked = st.form_submit_button("Send", type="primary", width="stretch")
    if summary:
        strength_override = st.slider(
            "Temporary strength (this chat only)",
            min_value=GRAFT_STRENGTH_MIN,
            max_value=GRAFT_STRENGTH_MAX,
            step=0.05,
            key="graft_chat_strength",
            help="Overrides the applied strength for messages sent from here. It never changes the concept, its saved pins, or the graft tab defaults, and resets to the graft's own strength when you pick a different graft or leave the tab.",
        )
    if st.button("Clear", key="graft_chat_clear", help="Clears the conversation. The loaded graft stays selected."):
        st.session_state.graft_chat_messages = []
        st.session_state.graft_chat_status = ""
        st.rerun()
    if send_clicked:
        _send_graft_chat_message(chat_prompt, selected, strength_override)
        st.rerun()


def _jlens_live_info() -> dict[str, Any]:
    return get_glass_info(
        st.session_state.llama_url,
        model_alias=st.session_state.llama_model_alias or None,
    )


def _jlens_send_message(prompt: str) -> None:
    prompt = prompt.strip()
    if not prompt:
        st.session_state.jlens_status = "Type a message first."
        return
    try:
        info = _jlens_live_info()
        steering = merge_interventions(st.session_state.jlens_interventions, info)
        st.session_state.jlens_chat_messages.append({"role": "user", "content": prompt})
        with st.spinner("Generating..."):
            output = chat_completion(
                st.session_state.llama_url,
                prompt,
                max_new_tokens=GRAFT_CHAT_MAX_NEW_TOKENS,
                temperature=float(st.session_state.get("temperature", 0.8) or 0.8),
                messages=st.session_state.jlens_chat_messages[-GRAFT_CHAT_HISTORY_MESSAGES:],
                model_alias=st.session_state.llama_model_alias or None,
                direct_activation_steering=steering,
                direct_activation_steering_supported=steering is not None,
            )
        st.session_state.jlens_chat_messages.append({
            "role": "assistant",
            "content": output or "(empty)",
            "interventions": len(st.session_state.jlens_interventions),
        })
        save_chat(st.session_state.jlens_chat_messages, label="Jacobian Lens chat", workspace="jlens")

        if st.session_state.jlens_auto_trace and jacobian_lens_supported(info):
            lens_status = get_lens_status(
                st.session_state.llama_url,
                model_alias=st.session_state.llama_model_alias or None,
            )
        else:
            lens_status = {}
        if lens_status.get("attached"):
            rendered = apply_chat_template_messages(
                st.session_state.llama_url,
                st.session_state.jlens_chat_messages[-GRAFT_CHAT_HISTORY_MESSAGES:],
                model_alias=st.session_state.llama_model_alias or None,
            )
            if not rendered:
                rendered = "\n".join(str(item.get("content") or "") for item in st.session_state.jlens_chat_messages)
            available_layers = [int(layer) for layer in lens_status.get("layers") or []]
            target_layer = int(lens_status.get("target_layer", -1))
            stride = max(1, int(st.session_state.jlens_layer_stride))
            layers = available_layers[::stride]
            if target_layer >= 0 and target_layer not in layers:
                layers.append(target_layer)
            st.session_state.jlens_last_trace = trace_glass_prompt(
                st.session_state.llama_url,
                rendered,
                model_alias=st.session_state.llama_model_alias or None,
                layers=sorted(set(layers)),
                streams=["resid_pre"],
                with_pieces=True,
                include_vectors=False,
                lens={
                    "top_k": int(st.session_state.jlens_top_k),
                    "return": ["top_tokens"],
                    "position_start": -int(st.session_state.jlens_position_window),
                    "position_end": -1,
                },
            )
        st.session_state.jlens_status = ""
    except Exception as exc:
        st.session_state.jlens_status = f"Jacobian Lens request failed: {exc}"


def _jlens_add_intervention(kind: str, row: dict[str, Any], token: dict[str, Any], band: int) -> None:
    try:
        layer = int(row["layer"])
        token_id = int(token["id"])
        available = sorted({
            int(item.get("layer", -1))
            for item in (st.session_state.jlens_last_trace or {}).get("layer_inputs", [])
            if isinstance(item, dict) and int(item.get("layer", -1)) >= 0
        })
        if available:
            available = [value for value in available if value < max(available)]
        layers = [value for value in available if abs(value - layer) <= band] if kind == "ablate" else [layer]
        for target_layer in layers or [layer]:
            result = lens_direction(
                st.session_state.llama_url,
                target_layer,
                token_id,
                model_alias=st.session_state.llama_model_alias or None,
            )
            st.session_state.jlens_interventions.append({
                "id": f"{time.time_ns()}-{target_layer}",
                "kind": kind,
                "layer": target_layer,
                "layers": [target_layer],
                "token_id": token_id,
                "piece": str(token.get("piece") or token_id),
                "strength": float(st.session_state.jlens_intervention_strength),
                "resid_norm": float(row.get("norm") or 0.0),
                "vector": result["vector"],
            })
        st.session_state.jlens_status = ""
    except Exception as exc:
        st.session_state.jlens_status = f"Could not build intervention: {exc}"


def _render_jlens_heatmap(project_out_supported: bool, final_layer: int) -> None:
    trace = st.session_state.get("jlens_last_trace")
    if not isinstance(trace, dict):
        return
    frame = heatmap_frame(trace)
    if not frame["layers"] or not frame["positions"]:
        st.info("The latest trace did not contain lens annotations.")
        return
    labels = ["final" if layer == final_layer else f"L{layer}" for layer in frame["layers"]]
    fig = go.Figure(go.Heatmap(
        x=frame["positions"],
        y=labels,
        z=frame["z"],
        colorscale="Viridis",
        colorbar={"title": "top-1 p"},
        hoverinfo="skip",
    ))
    # Plotly sends no selection from a heatmap, so an unseen marker on every
    # cell, row by row, takes the hover and the click
    fig.add_trace(go.Scatter(
        x=frame["positions"] * len(labels),
        y=[label for label in labels for _ in frame["positions"]],
        text=[text for row in frame["hover"] for text in row],
        mode="markers",
        marker={"opacity": 0},
        hovertemplate="position %{x}<br>%{y}<br>%{text}<extra></extra>",
    ))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis={"tickmode": "array", "tickvals": frame["positions"], "ticktext": frame["pieces"], "title": "token"},
        yaxis={"title": "residual layer"},
        height=max(360, 24 * len(frame["layers"])),
        hovermode="closest",
        hoverdistance=-1,  # however wide a cell is, the nearest marker is its own
    )
    event = st.plotly_chart(
        fig,
        width="stretch",
        key="jlens_heatmap",
        on_select="rerun",
        selection_mode="points",
    )
    points = event.get("selection", {}).get("points", []) if isinstance(event, dict) else []
    if points:
        row_index, col_index = divmod(int(points[0]["point_index"]), len(frame["positions"]))
        if row_index < len(frame["layers"]):
            st.session_state.jlens_selected_cell = {
                "layer": frame["layers"][row_index],
                "position": frame["positions"][col_index],
            }

    selected = st.session_state.get("jlens_selected_cell")
    if not isinstance(selected, dict):
        st.caption("Select a heatmap cell to create a steering, suppression, or ablation intervention.")
        return
    row = next((
        item for item in trace.get("layer_inputs", [])
        if isinstance(item, dict)
        and int(item.get("layer", -1)) == int(selected["layer"])
        and int(item.get("token_index", -1)) == int(selected["position"])
    ), None)
    tokens = ((row or {}).get("lens") or {}).get("top_tokens") or []
    if not row or not tokens:
        return
    st.markdown(f"**Selected: L{selected['layer']} · position {selected['position']}**")
    if int(selected["layer"]) >= final_layer:
        st.caption("The final residual is readout-only; choose an earlier layer to steer or ablate.")
        return
    band = st.slider("Ablation layer radius", 0, 4, 0, key="jlens_ablation_band")
    for index, token in enumerate(tokens):
        cols = st.columns([3, 1, 1, 1])
        cols[0].write(f"{token.get('piece') or token.get('id')} · p={float(token.get('prob') or 0):.3f}")
        for col, kind, label in zip(cols[1:], ("steer", "suppress", "ablate"), ("Steer +", "Suppress -", "Ablate")):
            disabled = kind == "ablate" and not project_out_supported
            help_text = "Rebuild the managed server to enable project-out ablation." if disabled else None
            if col.button(label, key=f"jlens_{kind}_{selected['layer']}_{selected['position']}_{index}", width="stretch", disabled=disabled, help=help_text):
                _jlens_add_intervention(kind, row, token, int(band))
                st.rerun()


def render_jacobian_lens_section(model_meta: dict | None, local_glass_info: dict | None) -> None:
    ui.title_anchor("jacobian_lens", "Jacobian Lens")
    ui.section_header("Jacobian Lens", "Read each residual layer through the model head, then steer or ablate what it predicts.")
    ensure_jlens_dirs()
    info = local_glass_info or {}
    no_answer = ""
    try:
        info = _jlens_live_info()
        invalidate_live_model_dependent_state(st.session_state, info)
        if st.session_state.llama_status is not None:
            st.session_state.llama_status.glass_info = info
    except ServerNoAnswer as exc:
        no_answer = str(exc)
    except Exception:
        pass
    supported = jacobian_lens_supported(info)
    if no_answer:
        st.warning(f"{no_answer}. Is the server running at the Server URL in Settings? One that is still loading its model may not answer yet.")
    elif not supported:
        st.warning("This server does not advertise Jacobian Lens support. Rebuild it with scripts/setup_llama_cpp_glass.py. Plain chat remains available.")

    d_model = int(info.get("embedding_width") or (model_meta or {}).get("hiddenSize") or 0)
    model_path = str((info.get("model") or {}).get("path") or st.session_state.llama_model_path or "")
    fingerprint = model_lens_fingerprint(model_path, d_model)
    lenses = list_lenses(fingerprint)
    lens_paths = [item["path"] for item in lenses]
    status: dict[str, Any] = {}
    if supported:
        try:
            status = get_lens_status(st.session_state.llama_url, model_alias=st.session_state.llama_model_alias or None)
        except Exception as exc:
            st.session_state.jlens_status = f"Could not read lens status: {exc}"
    attached_path = str(status.get("path") or "")
    if attached_path:
        st.session_state.jlens_active_lens = attached_path
    ensure_widget_choice("jlens_lens_picker", lens_paths, attached_path or (lens_paths[0] if lens_paths else ""))
    lens_cols = st.columns([5, 1, 1])
    with lens_cols[0]:
        selected_lens = st.selectbox(
            "Lens",
            lens_paths,
            format_func=lambda path: Path(path).stem,
            key="jlens_lens_picker",
            disabled=not lens_paths,
            placeholder="No fitted lenses for this model",
        ) if lens_paths else ""
    with lens_cols[1]:
        if st.button("Attach", key="jlens_attach", disabled=not supported or not selected_lens, width="stretch"):
            try:
                attach_lens(st.session_state.llama_url, selected_lens, model_alias=st.session_state.llama_model_alias or None)
                st.session_state.jlens_active_lens = selected_lens
                st.rerun()
            except Exception as exc:
                st.session_state.jlens_status = f"Attach failed: {exc}"
    with lens_cols[2]:
        if st.button("Detach", key="jlens_detach", disabled=not status.get("attached"), width="stretch"):
            try:
                detach_lens(st.session_state.llama_url, model_alias=st.session_state.llama_model_alias or None)
                st.session_state.jlens_active_lens = ""
                st.session_state.jlens_last_trace = None
                st.rerun()
            except Exception as exc:
                st.session_state.jlens_status = f"Detach failed: {exc}"
    if status.get("attached"):
        st.success(f"Attached: {Path(attached_path).name} · {len(status.get('layers') or [])} source layers")

    with st.expander("Fit a lens", expanded=not lenses):
        if not jacobian_lens_fit_supported(info):
            st.caption("Lens fitting is unavailable on this server build.")
        st.text_input("Corpus file", key="jlens_fit_corpus_path")
        fit_cols = st.columns(3)
        fit_cols[0].number_input("Prompts", min_value=1, max_value=1000, key="jlens_fit_prompts")
        fit_cols[1].number_input("Layer stride", min_value=1, max_value=16, key="jlens_fit_stride")
        fit_cols[2].number_input("Ridge", min_value=1e-8, max_value=1.0, format="%.6g", key="jlens_fit_ridge")
        if st.button("Fit lens", type="primary", key="jlens_fit", disabled=not jacobian_lens_fit_supported(info), width="stretch"):
            try:
                fresh = _jlens_live_info()
                if not jacobian_lens_fit_supported(fresh):
                    raise RuntimeError("The live server does not advertise lens fitting.")
                prompts = load_corpus_file(st.session_state.jlens_fit_corpus_path, int(st.session_state.jlens_fit_prompts))
                layers = default_fit_layers(int(fresh.get("layers") or 0), int(st.session_state.jlens_fit_stride))
                out_dir = lens_dir_for(fingerprint)
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / f"regression-{datetime.now().strftime('%Y%m%d-%H%M%S')}.gguf"
                with st.status("Fitting Jacobian Lens...", expanded=True) as progress:
                    result = fit_lens(
                        st.session_state.llama_url,
                        prompts,
                        layers,
                        out_path=out_path,
                        model_alias=st.session_state.llama_model_alias or None,
                        ridge=float(st.session_state.jlens_fit_ridge),
                        base_model=Path(model_path).name,
                        corpus_label=Path(st.session_state.jlens_fit_corpus_path).name,
                        progress=progress.write,
                    )
                    attach_lens(st.session_state.llama_url, result["path"], model_alias=st.session_state.llama_model_alias or None)
                    progress.update(label="Lens fitted and attached", state="complete")
                st.session_state.jlens_active_lens = result["path"]
                st.rerun()
            except Exception as exc:
                st.session_state.jlens_status = f"Fit failed: {exc}"

    control_cols = st.columns(4)
    control_cols[0].number_input("Lens top-k", 1, 20, key="jlens_top_k")
    control_cols[1].number_input("Trace layer stride", 1, 16, key="jlens_layer_stride")
    control_cols[2].number_input("Position window", 8, 256, key="jlens_position_window")
    control_cols[3].checkbox("Trace replies", key="jlens_auto_trace")

    if st.session_state.jlens_interventions:
        st.info(f"{len(st.session_state.jlens_interventions)} active intervention(s) will apply to each reply.")
        for index, item in enumerate(list(st.session_state.jlens_interventions)):
            intervention_id = str(item.get("id") or f"legacy-{item.get('kind')}-{item.get('layer')}-{item.get('token_id')}-{index}")
            item["id"] = intervention_id
            cols = st.columns([4, 2, 1])
            cols[0].write(f"{item['kind']} · {item.get('piece')} · L{item['layer']}")
            if item["kind"] == "ablate":
                cols[1].caption("Full projection")
            else:
                item["strength"] = cols[1].slider(
                    "Strength", 0.1, 3.0, float(item.get("strength") or 1.0), 0.05,
                    key=f"jlens_intervention_strength_{intervention_id}", label_visibility="collapsed",
                )
            if cols[2].button("Remove", key=f"jlens_remove_{intervention_id}", width="stretch"):
                st.session_state.jlens_interventions.pop(index)
                st.rerun()
        if st.button("Clear interventions", key="jlens_clear_interventions"):
            st.session_state.jlens_interventions = []
            st.rerun()

    if st.session_state.get("jlens_status"):
        st.warning(st.session_state.jlens_status)
    chat_box = st.container(height=360, border=True)
    with chat_box:
        if not st.session_state.jlens_chat_messages:
            ui.empty_state("No messages yet", "Attach a lens to trace replies, or use plain chat while fitting one.")
        for message in st.session_state.jlens_chat_messages:
            with st.chat_message(message["role"]):
                st.write(message["content"])
                if message["role"] == "assistant":
                    st.caption(f"interventions: {message.get('interventions', 0)}")
    with st.form("jlens_chat_form", clear_on_submit=True):
        cols = st.columns([5, 1])
        prompt = cols[0].text_input("Message", key="jlens_chat_prompt", label_visibility="collapsed", placeholder="Send a message...")
        send = cols[1].form_submit_button("Send", type="primary", width="stretch")
    if st.button("Clear chat", key="jlens_clear_chat"):
        st.session_state.jlens_chat_messages = []
        st.session_state.jlens_last_trace = None
        st.rerun()
    if send:
        _jlens_send_message(prompt)
        st.rerun()
    _render_jlens_heatmap(
        steering_project_out_supported(info),
        int(info.get("layers") or max((heatmap_frame(st.session_state.jlens_last_trace or {}).get("layers") or [-1]))),
    )


def restore_default_ui_settings() -> None:
    """Drop the persisted settings file and session values so init_state
    reseeds every persisted key from the app defaults on the next rerun."""
    UI_SETTINGS_PATH.unlink(missing_ok=True)
    for key in PERSISTED_UI_KEYS:
        st.session_state.pop(key, None)
    st.session_state.pop("_ui_settings_saved_snapshot", None)
    st.session_state.settings_status = "Settings restored to defaults."
    st.rerun()


def render_settings_expander(local_context: dict) -> None:
    with st.expander("Settings", expanded=False):
        ui.section_header("Settings", "Local model, server, and default view configuration.")
        if st.session_state.get("settings_status"):
            st.info(st.session_state.settings_status)
        st.text_input("Server URL", key="llama_url")
        model_items = router_model_dropdown_items()
        if model_items:
            labels, option_ids, current_alias, _ = _router_model_selector_state(model_items)
            _sync_router_model_selector_keys(option_ids, current_alias, "settings_model_selector")
            selected_model_alias = st.selectbox("Model", option_ids, format_func=lambda value: labels.get(value, value), key="settings_model_selector")
            if selected_model_alias != current_alias:
                # the Command Deck loads it at the top of the next run
                st.session_state.router_model_pending_alias = selected_model_alias
                st.rerun()
            if st.session_state.get("llama_model_path"):
                st.caption(f"GGUF path: {st.session_state.llama_model_path}")
        else:
            st.caption("Refresh models to load router model choices.")
        st.text_input(
            "Saved llama-server binary path",
            key="llama_server_bin",
            help="Saved for launcher configuration. Changing this field does not restart the currently running backend.",
        )
        # as a callback it runs before the page's widgets: other weights behind
        # the same address reset session keys that the map's widgets own
        st.button("Refresh models", key="settings_check_server", width="stretch", on_click=check_configured_server)
        st.number_input(
            "Experiments disk cap (GB)",
            min_value=0.0,
            max_value=500.0,
            step=1.0,
            key="experiments_max_gb",
            help="After each run, the oldest run directories under data/experiments are deleted until total size fits under this cap. The 3 newest runs are always kept. Set 0 to disable pruning.",
        )
        st.caption("Steering, map, and generation settings persist to data/ui_settings.json and survive runs and restarts.")
        if st.button("Restore default settings", key="settings_restore_defaults", width="stretch"):
            restore_default_ui_settings()
        render_server_status_panel()
        ui.property_list(display_property_rows(local_context["property_rows"]))
        for err in local_context["errors"]:
            st.warning(f"{err}. The path comes from the server for the active model; until this computer can read that file, its metadata and tensors stay unknown here.")
        tensors = local_context.get("tensors_df", pd.DataFrame())
        st.subheader(f"Tensor index: {len(tensors)} GGUF tensor entries" if not tensors.empty else "Tensor index")
        plot_if_present(gguf_tensor_shape_scatter_fig(tensors), key_hint="tensor_shape")
        if not tensors.empty:
            st.dataframe(tensors, width="stretch", height=220)
        else:
            ui.empty_state("No tensor index", "Read from the active model's GGUF file. Choose a model in the Command Deck whose file is on this computer.")


def run_app() -> None:
    init_state()
    auto_refresh_router_models_on_launch()
    invalidate_model_dependent_state(st.session_state, st.session_state.get("llama_model_path", ""), st.session_state.get("llama_model_alias", ""))
    active_backend = normalize_chat_backend(CHAT_BACKEND_LOCAL)
    local_context = local_gguf_context(st.session_state.get("llama_model_path", ""), st.session_state.get("llama_model_alias", ""), active_backend)
    summary = local_summary(local_context)
    steer_tooltips = ensure_tooltips("steer", STEER_CONTROL_METADATA)

    local_glass_info = st.session_state.llama_status.glass_info if st.session_state.llama_status else {}
    local_steering_supported = direct_activation_steering_supported(local_glass_info)
    include_trace_vectors = trace_vectors_supported(local_glass_info)
    trace_active = st.session_state.get("local_dashboard_trace") is not None

    ui.hud(
        title="Operation Glass Skull",
        subtitle="Command Deck for local llama.cpp runs, activation maps, direct steering, and reports.",
        stats=local_context["hud_stats"],
        pills_html="".join([
            ui.pill(f"Model: {active_model_label()}", ui.GREEN),
            ui.pill(f"Server: {st.session_state.llama_url}", ui.TEAL),
            ui.pill("Tracing active" if trace_active else "Trace idle", ui.AMBER if trace_active else ui.SLATE, pulse=trace_active),
            ui.pill(server_status_label("Server", st.session_state.llama_status), ui.server_status_color(st.session_state.llama_status)),
        ]),
    )
    ui.render_scroll_nav()
    ui.title_anchor("command_deck", "Command Deck")
    st.markdown('<div class="gs-command-deck">Command Deck</div>', unsafe_allow_html=True)
    render_command_deck_model_selector()
    model_meta = build_model_meta(summary, local_context, active_backend)
    # Top-level workspace tabs. A keyed segmented control keeps the selection
    # across reruns (st.tabs snaps back to the first tab on every rerun);
    # persisted widget keys survive the unrendered tab via keep_ui_settings_alive.
    deck_tabs = {"micro": "Micro · Node Mapping", "graft": "Activation Graft", "jlens": "Jacobian Lens", "chat": "Chat"}
    ensure_segmented_choice("command_deck_tab", list(deck_tabs), "micro")
    active_deck_tab = st.segmented_control(
        "Workspace",
        list(deck_tabs),
        format_func=lambda value: deck_tabs.get(value, value),
        key="command_deck_tab",
        label_visibility="collapsed",
    ) or "micro"
    if active_deck_tab == "graft":
        render_activation_graft_section(model_meta, local_glass_info)
        render_settings_expander(local_context)
    elif active_deck_tab == "jlens":
        render_jacobian_lens_section(model_meta, local_glass_info)
        render_settings_expander(local_context)
    elif active_deck_tab == "chat":
        render_graft_chat_section(model_meta, local_glass_info)
        render_settings_expander(local_context)
    else:
        render_micro_help()
        render_run_section(active_backend, summary, local_glass_info, local_steering_supported, include_trace_vectors)
        render_tokenization_panel(active_backend)
        try:
            render_map_section(summary, local_context, local_glass_info)
        except Exception as exc:
            st.warning(f"Activation map failed to render: {exc}")
            log_send_event("map_render_failed", run_id=st.session_state.get("active_run_id"), prompt_count=0, backend_url=st.session_state.get("llama_url"), success=False, exception=str(exc), traceback=traceback.format_exc())
        render_direct_activation_steering_panel(local_glass_info, model_meta, steer_tooltips)
        render_reports_section()
        render_settings_expander(local_context)
    save_ui_settings_if_changed(st.session_state)


run_app()
