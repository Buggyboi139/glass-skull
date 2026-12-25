from __future__ import annotations

import ast
import time
import traceback
import types
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from glass_skull.direct_activation_steering import MAX_DIRECT_ACTIVATION_STEERING_TARGETS, selected_activation_target_from_group
from glass_skull.prompt_loader import PromptItem
from glass_skull.run_artifacts import build_run_artifact
from glass_skull.ui_local import append_map_batch_history, batch_items_from_inputs


class RerunSignal(BaseException):
    pass


class SessionState(dict):
    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


class WidgetLockedSessionState(SessionState):
    def __init__(self, *args: Any, locked_keys: set[str] | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.locked_keys = locked_keys or set()

    def __setitem__(self, key: str, value: Any) -> None:
        if key in self.get("locked_keys", set()):
            raise RuntimeError(f"st.session_state.{key} cannot be modified after widget instantiation")
        super().__setitem__(key, value)


class FakeStatus:
    def __init__(self, app: "FakeStreamlit") -> None:
        self.app = app
        self.lines: list[str] = []
        self.updates: list[dict[str, Any]] = []

    def __enter__(self) -> "FakeStatus":
        self.app.status_blocks.append(self)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False

    def write(self, value: str) -> None:
        self.lines.append(str(value))

    def update(self, **kwargs: Any) -> None:
        self.updates.append(dict(kwargs))


class FakePlaceholder:
    def __init__(self, app: "FakeStreamlit") -> None:
        self.app = app
        self.messages: list[str] = []
        self.cleared = False

    def info(self, value: str) -> None:
        self.messages.append(str(value))

    def empty(self) -> None:
        self.cleared = True


class FakeProgress:
    def __init__(self, app: "FakeStreamlit", initial: float) -> None:
        self.app = app
        self.values = [initial]
        self.cleared = False

    def progress(self, value: float) -> None:
        self.values.append(value)

    def empty(self) -> None:
        self.cleared = True


class FakeStreamlit:
    def __init__(self) -> None:
        self.session_state = SessionState(
            chat_messages=[],
            llama_model_alias="local",
            llama_model_path="/models/local.gguf",
            llama_server_bin="/repo/managed/llama.cpp-glass/build/bin/llama-server",
            local_dashboard_trace_meta={},
            behavior_profile="concise_helpfulness",
            behavior_run_history=[],
            map_batch_history=[],
            map_batch_index=-1,
            last_behavior_artifact=None,
            last_behavior_scores=pd.DataFrame(),
            send_busy=False,
        )
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.infos: list[str] = []
        self.successes: list[str] = []
        self.status_blocks: list[FakeStatus] = []
        self.progress_blocks: list[FakeProgress] = []
        self.placeholders: list[FakePlaceholder] = []

    def warning(self, value: str) -> None:
        self.warnings.append(str(value))

    def error(self, value: str) -> None:
        self.errors.append(str(value))

    def info(self, value: str) -> None:
        self.infos.append(str(value))

    def success(self, value: str) -> None:
        self.successes.append(str(value))

    def status(self, *args: Any, **kwargs: Any) -> FakeStatus:
        return FakeStatus(self)

    def progress(self, initial: float) -> FakeProgress:
        progress = FakeProgress(self, initial)
        self.progress_blocks.append(progress)
        return progress

    def empty(self) -> FakePlaceholder:
        placeholder = FakePlaceholder(self)
        self.placeholders.append(placeholder)
        return placeholder

    def spinner(self, text: str) -> Any:
        return nullcontext()

    def rerun(self) -> None:
        raise RerunSignal()


def load_main_functions(names: set[str], namespace: dict[str, Any]) -> dict[str, Any]:
    source = Path("main.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    found = {node.name for node in body}
    missing = names - found
    assert not missing, f"missing main.py functions: {sorted(missing)}"
    ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
    exec(compile(ast.Module(body=body, type_ignores=[]), "main.py", "exec"), namespace)
    return {name: namespace[name] for name in names}


def fake_artifact(run_id: str, prompts: list[dict[str, Any]]) -> dict[str, Any]:
    return build_run_artifact(
        run_id=run_id,
        mode="Batch run" if len(prompts) > 1 else "Single message",
        backend="llama.cpp",
        model="local",
        prompts=[
            {
                "prompt_id": prompt.get("prompt_id", index),
                "label": prompt.get("label", f"prompt-{index}"),
                "prompt": prompt["prompt"],
                "output": prompt.get("output", ""),
                "error": prompt.get("error"),
                "trace_rows": prompt.get("trace_rows", []),
                "metadata": {"run_id": run_id},
            }
            for index, prompt in enumerate(prompts)
        ],
    )


def base_namespace(st: FakeStreamlit, events: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    events = events if events is not None else []

    def store_behavior_artifact(artifact: dict[str, Any]) -> pd.DataFrame:
        st.session_state.last_behavior_artifact = artifact
        st.session_state.last_behavior_scores = pd.DataFrame()
        return st.session_state.last_behavior_scores

    return {
        "Any": Any,
        "datetime": datetime,
        "pd": pd,
        "time": time,
        "traceback": traceback,
        "MAX_DIRECT_ACTIVATION_STEERING_TARGETS": MAX_DIRECT_ACTIVATION_STEERING_TARGETS,
        "st": st,
        "append_map_batch_history": append_map_batch_history,
        "active_model_label": lambda: "local",
        "new_run_id": lambda prefix="run": f"{prefix}_test",
        "_active_backend_url": lambda chat_backend: "http://127.0.0.1:8080",
        "managed_backend_process_model_path": lambda value=None: "/models/local.gguf",
        "resolve_trace_plan": lambda *args, **kwargs: {"layers": [0], "backend_info": {"capabilities": {"trace": {"layer_inputs": {"supported": True}}}}},
        "trace_vectors_supported": lambda info: True,
        "trace_glass_prompt": lambda *args, **kwargs: {"layer_inputs": []},
        "set_local_dashboard_trace": lambda *args, **kwargs: None,
        "get_glass_info": lambda *args, **kwargs: {"capabilities": {"direct_activation_steering": {"supported": True}}},
        "direct_activation_steering_supported": lambda info: True,
        "chat_completion": lambda *args, **kwargs: "assistant reply",
        "record_last_sent_payload": lambda *args, **kwargs: None,
        "save_chat": lambda messages: None,
        "single_trace_artifact_from_llama": lambda trace_payload, dash_meta, output="", error=None, trace_error=None: fake_artifact(
            st.session_state.active_run_id,
            [{"prompt_id": 0, "prompt": dash_meta.get("prompt", ""), "output": output, "error": error}],
        ),
        "store_behavior_artifact": store_behavior_artifact,
        "persist_single_run_artifact": lambda *args, **kwargs: None,
        "log_run": lambda *args, **kwargs: None,
        "log_send_event": lambda event, **fields: events.append({"event": event, **fields}),
    }


def run_single(namespace: dict[str, Any], *, auto_trace: bool = False) -> None:
    funcs = load_main_functions({"chat_history_for_send", "reset_map_selection_for_new_run", "_request_rerender_log", "_run_single_prompt"}, namespace)
    try:
        funcs["_run_single_prompt"](
            "hello",
            "llama.cpp",
            {"layers": 1},
            auto_trace,
            16,
            0.2,
            True,
            {"capabilities": {"direct_activation_steering": {"supported": True}}},
            True,
            {"enabled": True, "targets": []},
            None,
        )
    except RerunSignal:
        pass


def run_batch(namespace: dict[str, Any], prompt_items: list[PromptItem]) -> None:
    funcs = load_main_functions({"batch_chat_messages", "reset_map_selection_for_new_run", "_request_rerender_log", "_run_batch"}, namespace)
    try:
        funcs["_run_batch"](
            prompt_items,
            "llama.cpp",
            {"layers": 1},
            False,
            16,
            0.2,
            True,
            {"capabilities": {"direct_activation_steering": {"supported": True}}},
            True,
            {"enabled": True, "targets": []},
            None,
        )
    except RerunSignal:
        pass


def test_batch_parser_ignores_empty_lines_and_preserves_valid_prompts() -> None:
    items = batch_items_from_inputs(pasted_payload="\n alpha \n\nbeta\n   \ngamma  ")

    assert [item.prompt for item in items] == ["alpha", "beta", "gamma"]
    assert [item.prompt_id for item in items] == [0, 1, 2]


def test_direct_steering_quick_toggle_off_stores_strength_and_sets_zero() -> None:
    st = FakeStreamlit()
    st.session_state.direct_steering_strength = 0.65
    namespace = base_namespace(st)
    namespace["DEFAULT_DIRECT_STEERING_STRENGTH"] = 0.4
    funcs = load_main_functions({"_state_float", "apply_direct_steering_quick_toggle"}, namespace)

    funcs["apply_direct_steering_quick_toggle"](False)

    assert st.session_state.direct_steering_strength == 0.0
    assert st.session_state.direct_steering_previous_strength == 0.65


def test_direct_steering_quick_toggle_on_restores_previous_strength() -> None:
    st = FakeStreamlit()
    st.session_state.direct_steering_strength = 0.0
    st.session_state.direct_steering_previous_strength = 0.65
    namespace = base_namespace(st)
    namespace["DEFAULT_DIRECT_STEERING_STRENGTH"] = 0.4
    funcs = load_main_functions({"_state_float", "apply_direct_steering_quick_toggle"}, namespace)

    funcs["apply_direct_steering_quick_toggle"](True)

    assert st.session_state.direct_steering_strength == 0.65
    assert st.session_state.direct_steering_previous_strength == 0.65


def test_map_send_to_steering_fills_target_and_requests_rerun() -> None:
    st = FakeStreamlit()
    st.session_state.map_annotation_selected_group = ""
    st.session_state.direct_steering_targets = ""
    namespace = base_namespace(st)
    namespace["selected_activation_target_from_group"] = selected_activation_target_from_group
    funcs = load_main_functions({"apply_map_component_selection", "handle_map_component_selection"}, namespace)

    with pytest.raises(RerunSignal):
        funcs["handle_map_component_selection"](
            {"type": "glass-skull-map-node-send-to-steering", "sourcePane": "box1-node", "groupId": "L10-N1875", "layerId": "L10"},
            [{"groupId": "L10-N1875", "nodeId": "L10-N1875", "layerId": "L10"}],
        )

    assert st.session_state.map_annotation_selected_group == "L10-N1875"
    assert st.session_state.direct_steering_targets == "L10-N1875"


def test_map_send_to_steering_appends_once_and_ignores_replayed_component_event() -> None:
    st = FakeStreamlit()
    st.session_state.map_annotation_selected_group = ""
    st.session_state.direct_steering_targets = "L1-N1\nL2-N2"
    st.session_state.direct_steering_strength = 0.9
    st.session_state.direct_steering_previous_strength = 0.9
    namespace = base_namespace(st)
    namespace["selected_activation_target_from_group"] = selected_activation_target_from_group
    funcs = load_main_functions({"apply_map_component_selection", "handle_map_component_selection"}, namespace)
    selection = {
        "type": "glass-skull-map-node-send-to-steering",
        "sourcePane": "box1-node",
        "groupId": "L10-N1875",
        "layerId": "L10",
        "sequence": 4,
    }
    groups = [{"groupId": "L10-N1875", "nodeId": "L10-N1875", "layerId": "L10"}]

    with pytest.raises(RerunSignal):
        funcs["handle_map_component_selection"](selection, groups)

    assert st.session_state.direct_steering_targets == "L1-N1\nL2-N2\nL10-N1875"
    assert st.session_state.direct_steering_strength == 0.9
    st.session_state.direct_steering_targets = "L1-N1\nL2-N2\nL10-N1875\nL11-N11"

    changed = funcs["apply_map_component_selection"](selection, groups)

    assert changed is False
    assert st.session_state.direct_steering_targets == "L1-N1\nL2-N2\nL10-N1875\nL11-N11"
    assert st.session_state.direct_steering_strength == 0.9


def test_map_multi_select_replaces_steering_targets_and_reruns() -> None:
    st = FakeStreamlit()
    st.session_state.map_annotation_selected_group = ""
    st.session_state.direct_steering_targets = "L9-N9"
    namespace = base_namespace(st)
    namespace["selected_activation_target_from_group"] = selected_activation_target_from_group
    funcs = load_main_functions(
        {"apply_map_component_selection", "apply_map_multi_selection", "handle_map_component_selection"},
        namespace,
    )
    groups = [
        {"groupId": f"L{layer}-N{node}", "nodeId": f"L{layer}-N{node}", "layerId": f"L{layer}"}
        for layer, node in [(1, 10), (2, 20), (3, 30)]
    ]

    with pytest.raises(RerunSignal):
        funcs["handle_map_component_selection"](
            {
                "type": "glass-skull-map-nodes-multi-selected",
                "sourcePane": "box1",
                "groupIds": ["L1-N10", "L2-N20", "L3-N30"],
                "sequence": 7,
            },
            groups,
        )

    assert st.session_state.direct_steering_targets == "L1-N10\nL2-N20\nL3-N30"
    assert st.session_state.map_annotation_selected_group == "L1-N10"
    assert "3 nodes" in st.session_state.map_annotation_status


def test_map_multi_select_dedupes_truncates_and_ignores_replayed_event() -> None:
    st = FakeStreamlit()
    st.session_state.map_annotation_selected_group = ""
    st.session_state.direct_steering_targets = ""
    namespace = base_namespace(st)
    namespace["selected_activation_target_from_group"] = selected_activation_target_from_group
    funcs = load_main_functions(
        {"apply_map_component_selection", "apply_map_multi_selection"},
        namespace,
    )
    count = MAX_DIRECT_ACTIVATION_STEERING_TARGETS + 5
    group_ids = [f"L1-N{node}" for node in range(count)] + ["L1-N0", "unknown-group"]
    groups = [{"groupId": f"L1-N{node}", "nodeId": f"L1-N{node}", "layerId": "L1"} for node in range(count)]
    selection = {
        "type": "glass-skull-map-nodes-multi-selected",
        "sourcePane": "box1",
        "groupIds": group_ids,
        "sequence": 3,
    }

    changed = funcs["apply_map_component_selection"](selection, groups)

    assert changed is True
    targets = st.session_state.direct_steering_targets.split("\n")
    assert len(targets) == MAX_DIRECT_ACTIVATION_STEERING_TARGETS
    assert len(set(targets)) == MAX_DIRECT_ACTIVATION_STEERING_TARGETS
    assert "Truncated" in st.session_state.map_annotation_status

    st.session_state.direct_steering_targets = "L5-N5"
    assert funcs["apply_map_component_selection"](selection, groups) is False
    assert st.session_state.direct_steering_targets == "L5-N5"


def test_graft_layer_count_prefers_live_server_info_over_gguf_meta() -> None:
    funcs = load_main_functions({"_graft_layer_count"}, {})
    layer_count = funcs["_graft_layer_count"]

    # the server knows what is actually loaded; GGUF meta may describe a
    # previously selected model
    assert layer_count({"layerCount": 60}, {"layers": 40}) == 40
    assert layer_count({"layerCount": 48}, {}) == 48
    assert layer_count({}, {"model": {"n_layer": 36}}) == 36


def test_graft_layer_count_returns_zero_instead_of_guessing() -> None:
    # a silent fixed fallback once built 40-layer-model concepts at the
    # 32-layer band (12-22); unknown depth must block the build instead
    funcs = load_main_functions({"_graft_layer_count"}, {})
    layer_count = funcs["_graft_layer_count"]

    assert layer_count(None, None) == 0
    assert layer_count({}, {}) == 0
    assert layer_count({"layerCount": 0}, {"model": {"id": "x"}}) == 0
    assert layer_count({}, {"layers": [1, 2, 3]}) == 0
    assert layer_count({}, {"layers": True}) == 0
    assert layer_count({}, {"layers": "not-a-number"}) == 0


def test_graft_build_glass_info_fetch_is_live_and_failure_safe() -> None:
    st = FakeStreamlit()
    st.session_state.llama_url = "http://local:8080"
    st.session_state.llama_model_alias = "qwen-alias"
    calls: list[dict[str, Any]] = []

    def fake_get_glass_info(base_url: str, model_alias: str | None = None, timeout: float = 5.0) -> dict[str, Any]:
        calls.append({"base_url": base_url, "model_alias": model_alias})
        return {"layers": 40, "embedding_width": 2048}

    namespace = {"st": st, "get_glass_info": fake_get_glass_info, "Any": Any}
    funcs = load_main_functions({"_fetch_graft_glass_info"}, namespace)

    info = funcs["_fetch_graft_glass_info"]()
    assert info == {"layers": 40, "embedding_width": 2048}
    assert calls == [{"base_url": "http://local:8080", "model_alias": "qwen-alias"}]

    def broken_get_glass_info(base_url: str, model_alias: str | None = None, timeout: float = 5.0) -> dict[str, Any]:
        raise RuntimeError("server offline")

    namespace["get_glass_info"] = broken_get_glass_info
    assert funcs["_fetch_graft_glass_info"]() == {}


def test_graft_concept_model_mismatch_is_caught_client_side() -> None:
    namespace = {"active_model_label": lambda: "model-B", "Any": Any}
    funcs = load_main_functions({"_graft_concept_model_error"}, namespace)
    check = funcs["_graft_concept_model_error"]

    concept = {"name": "sarcasm", "model": "model-A", "summary_stats": {"hidden_size": 2816}}
    error = check(concept, 2048)
    assert "model-A" in error and "model-B" in error

    same_label_wrong_width = {"name": "s", "model": "model-B", "summary_stats": {"hidden_size": 2816}}
    assert "hidden size 2816" in check(same_label_wrong_width, 2048)

    matching = {"name": "s", "model": "model-B", "summary_stats": {"hidden_size": 2048}}
    assert check(matching, 2048) == ""
    unknown_meta = {"name": "s", "model": "", "summary_stats": {}}
    assert check(unknown_meta, 0) == ""


def test_graft_saved_pin_recall_queues_controls_without_model_call() -> None:
    st = FakeStreamlit()
    namespace = base_namespace(st)
    model_calls: list[dict[str, Any]] = []
    namespace["run_steering"] = lambda *args, **kwargs: model_calls.append({"args": args, "kwargs": kwargs})
    funcs = load_main_functions({"_load_graft_saved_run_into_state"}, namespace)
    run = {
        "id": "run-1",
        "saved": True,
        "concept_id": "concept-1",
        "concept_label": "sarcasm",
        "steering_mode": "inverse",
        "token_scope": "all",
        "strength_multiplier": 1.35,
        "results": [{"prompt": "first prompt"}, {"prompt": "second prompt"}],
    }

    funcs["_load_graft_saved_run_into_state"](run)

    assert model_calls == []
    assert st.session_state.graft_last_run == run
    assert st.session_state.graft_last_concept_id == "concept-1"
    assert st.session_state.graft_selected_concept_pending == "concept-1"
    assert st.session_state.graft_target_prompts_pending == "first prompt\nsecond prompt"
    assert st.session_state.graft_mode_pending == "inverse"
    assert "graft_scope_pending" not in st.session_state
    assert st.session_state.graft_run_scope_override == "all"
    assert st.session_state.graft_run_scope_override_concept_id == "concept-1"
    assert st.session_state.graft_strength_mult_pending == 1.35


def test_graft_pin_editors_resync_after_metadata_update() -> None:
    st = FakeStreamlit()
    namespace = base_namespace(st)
    saved_runs = {
        "run-1": {
            "id": "run-1",
            "concept_label": "c",
            "created_at": "2026-01-01T00:00:00+00:00",
            "updated_at": "2026-01-01T00:00:00+00:00",
            "title": "Original title",
            "notes": "original notes",
        }
    }
    namespace["load_run"] = lambda run_id: dict(saved_runs[run_id])
    funcs = load_main_functions(
        {"_default_graft_pin_title", "_graft_run_editor_marker", "_sync_graft_current_pin_editor", "_sync_graft_saved_pin_editor"},
        namespace,
    )

    funcs["_sync_graft_current_pin_editor"](saved_runs["run-1"])
    funcs["_sync_graft_saved_pin_editor"]("run-1")
    saved_runs["run-1"] = {
        **saved_runs["run-1"],
        "updated_at": "2026-01-01T00:01:00+00:00",
        "title": "Edited title",
        "notes": "edited notes",
    }

    funcs["_sync_graft_current_pin_editor"](saved_runs["run-1"])
    funcs["_sync_graft_saved_pin_editor"]("run-1")

    assert st.session_state.graft_pin_title == "Edited title"
    assert st.session_state.graft_pin_notes == "edited notes"
    assert st.session_state.graft_saved_pin_title == "Edited title"
    assert st.session_state.graft_saved_pin_notes == "edited notes"


def test_steering_payload_supports_more_than_ten_targets() -> None:
    from glass_skull.direct_activation_steering import build_direct_activation_steering_payload

    targets = "\n".join(f"L{layer}-N{node}" for layer in range(4) for node in range(8))
    payload = build_direct_activation_steering_payload(
        enabled=True,
        targets=targets,
        direction="Toward",
        strength=4.0,
        token_scope="all",
    )
    assert payload is not None and len(payload["targets"]) == 32

    too_many = "\n".join(f"L1-N{node}" for node in range(MAX_DIRECT_ACTIVATION_STEERING_TARGETS + 1))
    with pytest.raises(ValueError):
        build_direct_activation_steering_payload(
            enabled=True,
            targets=too_many,
            direction="Toward",
            strength=4.0,
            token_scope="all",
        )


def test_comparer_selection_does_not_mutate_instantiated_annotation_widget() -> None:
    state = WidgetLockedSessionState(
        map_annotation_selected_group="L0-N5",
        map_annotation_selected_group_widget="L0-N5",
        locked_keys={"map_annotation_selected_group_widget"},
    )
    namespace = {
        "st": types.SimpleNamespace(session_state=state),
        "Any": Any,
        "selected_activation_target_from_group": selected_activation_target_from_group,
    }
    funcs = load_main_functions({"apply_map_component_selection"}, namespace)

    changed = funcs["apply_map_component_selection"](
        {"type": "glass-skull-map-node-selected", "sourcePane": "comparison", "groupId": "L0-N7", "layerId": "L0"},
        [{"groupId": "L0-N5", "layerId": "L0"}, {"groupId": "L0-N7", "layerId": "L0"}],
    )

    assert changed is True
    assert state["map_annotation_selected_group"] == "L0-N7"
    assert state["map_annotation_selected_group_widget"] == "L0-N5"
    assert state["map_annotation_selected_group_widget_pending"] == "L0-N7"


def test_pending_annotation_widget_sync_applies_before_selectbox_render() -> None:
    state = SessionState(
        map_annotation_selected_group="L0-N7",
        map_annotation_selected_group_widget="L0-N5",
        map_annotation_selected_group_widget_pending="L0-N7",
    )
    namespace = {"st": types.SimpleNamespace(session_state=state), "Any": Any}
    funcs = load_main_functions({"sync_map_annotation_selected_group_widget"}, namespace)

    funcs["sync_map_annotation_selected_group_widget"]({"L0-N5": "old", "L0-N7": "new"}, "L0-N5")

    assert state["map_annotation_selected_group_widget"] == "L0-N7"
    assert state["map_annotation_selected_group_widget_pending"] == ""


def test_reset_map_selection_for_new_run_preserves_steering_selection_and_strength() -> None:
    st = FakeStreamlit()
    st.session_state.map_selected_prompt = "1"
    st.session_state.map_selected_batch = "batch-1"
    st.session_state.map_selected_token = 4
    st.session_state.map_annotation_selected_group = "L10-N1875"
    st.session_state.map_annotation_selected_group_widget = "L10-N1875"
    st.session_state.map_steering_selected_target = {"node_id": "L10-N1875", "layer": 10, "node": 1875}
    st.session_state.direct_steering_targets = "L10-N1875"
    st.session_state.direct_steering_strength = 0.65
    st.session_state.direct_steering_previous_strength = 0.65
    namespace = base_namespace(st)
    funcs = load_main_functions({"reset_map_selection_for_new_run"}, namespace)

    funcs["reset_map_selection_for_new_run"]()

    assert st.session_state.map_selected_prompt is None
    assert st.session_state.map_selected_batch is None
    assert st.session_state.map_selected_token is None
    assert st.session_state.map_selected_token_choice == "all_prompt_tokens"
    assert st.session_state.map_token_selection_mode == "all_prompt_tokens"
    assert st.session_state.map_annotation_selected_group == "L10-N1875"
    assert st.session_state.map_annotation_selected_group_widget == "L10-N1875"
    assert st.session_state.map_steering_selected_target["node_id"] == "L10-N1875"
    assert st.session_state.direct_steering_targets == "L10-N1875"
    assert st.session_state.direct_steering_strength == 0.65
    assert st.session_state.direct_steering_previous_strength == 0.65


def test_single_send_updates_state_and_clears_busy_on_success() -> None:
    st = FakeStreamlit()
    namespace = base_namespace(st)

    run_single(namespace)

    assert st.session_state.chat_messages[-2]["content"] == "hello"
    assert st.session_state.chat_messages[-1]["content"] == "assistant reply"
    assert st.session_state.last_run_status["generation_error"] is None
    assert st.session_state.send_busy is False


def test_single_trace_failure_does_not_suppress_chat_and_generation_runs_first() -> None:
    st = FakeStreamlit()
    order: list[str] = []
    namespace = base_namespace(st)

    def chat_completion(*args: Any, **kwargs: Any) -> str:
        order.append("chat")
        return "assistant reply"

    def trace_glass_prompt(*args: Any, **kwargs: Any) -> dict[str, Any]:
        order.append("trace")
        raise RuntimeError("trace socket closed")

    namespace["chat_completion"] = chat_completion
    namespace["trace_glass_prompt"] = trace_glass_prompt

    run_single(namespace, auto_trace=True)

    assert order.index("chat") < order.index("trace")
    assert st.session_state.chat_messages[-1]["content"] == "assistant reply"
    assert st.session_state.last_run_status["trace_error"] == "trace socket closed"
    assert st.session_state.send_busy is False


def test_single_map_artifact_failure_does_not_suppress_chat_response() -> None:
    st = FakeStreamlit()
    namespace = base_namespace(st)
    namespace["single_trace_artifact_from_llama"] = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("artifact write failed"))

    run_single(namespace)

    assert st.session_state.chat_messages[-1]["content"] == "assistant reply"
    assert st.session_state.last_run_status["map_error"] == "artifact write failed"
    assert st.session_state.send_busy is False


def test_batch_send_updates_chat_state_and_one_latest_map_history_item() -> None:
    st = FakeStreamlit()
    st.session_state.map_selected_batch = "batch-1"
    st.session_state.map_selected_prompt = "1"
    st.session_state.map_selected_token = 4
    namespace = base_namespace(st)
    prompts = [
        PromptItem(prompt_id=0, prompt="alpha"),
        PromptItem(prompt_id=1, prompt="beta"),
        PromptItem(prompt_id=2, prompt="gamma"),
    ]
    artifact = fake_artifact(
        "batch_test",
        [
            {"prompt_id": 0, "prompt": "alpha", "output": "A"},
            {"prompt_id": 1, "prompt": "beta", "output": "B"},
            {"prompt_id": 2, "prompt": "gamma", "output": "C"},
        ],
    )

    namespace["run_fuzz_experiment"] = lambda **kwargs: {
        "summary": {
            "run_id": "batch_test",
            "prompt_count": 3,
            "error_count": 0,
            "trace_supported": False,
            "artifact_path": "/tmp/artifact.json",
            "report_path": "/tmp/report.md",
        },
        "records": [
            {"prompt": "alpha", "output": "A", "error": None},
            {"prompt": "beta", "output": "B", "error": None},
            {"prompt": "gamma", "output": "C", "error": None},
        ],
        "artifact": artifact,
    }

    run_batch(namespace, prompts)

    assert "Batch run: 3 prompts" in st.session_state.chat_messages[-2]["content"]
    assert "alpha" in st.session_state.chat_messages[-1]["content"]
    assert "A" in st.session_state.chat_messages[-1]["content"]
    assert st.session_state.last_run_status["trace_error"] is None
    assert len(st.session_state.map_batch_history) == 1
    assert st.session_state.map_batch_history[0]["artifact"]["run_id"] == "batch_test"
    assert st.session_state.map_batch_index == 0
    assert st.session_state.map_selected_batch is None
    assert st.session_state.map_selected_prompt is None
    assert st.session_state.map_selected_token is None
    assert st.session_state.send_busy is False


def test_batch_per_prompt_errors_are_visible_and_busy_clears() -> None:
    st = FakeStreamlit()
    namespace = base_namespace(st)
    prompts = [PromptItem(prompt_id=0, prompt="alpha"), PromptItem(prompt_id=1, prompt="beta")]
    artifact = fake_artifact(
        "batch_test",
        [
            {"prompt_id": 0, "prompt": "alpha", "output": "", "error": "backend timeout"},
            {"prompt_id": 1, "prompt": "beta", "output": "B", "error": None},
        ],
    )
    namespace["run_fuzz_experiment"] = lambda **kwargs: {
        "summary": {
            "run_id": "batch_test",
            "prompt_count": 2,
            "error_count": 1,
            "trace_supported": False,
            "artifact_path": "/tmp/artifact.json",
            "report_path": "/tmp/report.md",
        },
        "records": [
            {"prompt": "alpha", "output": "", "error": "backend timeout"},
            {"prompt": "beta", "output": "B", "error": None},
        ],
        "artifact": artifact,
    }

    run_batch(namespace, prompts)

    assert "1/2 prompts failed" in st.session_state.last_run_status["generation_error"]
    assert "backend timeout" in st.session_state.chat_messages[-1]["content"]
    assert st.session_state.send_busy is False


def test_batch_backend_exception_surfaces_error_logs_traceback_and_clears_busy() -> None:
    st = FakeStreamlit()
    events: list[dict[str, Any]] = []
    namespace = base_namespace(st, events)
    namespace["run_fuzz_experiment"] = lambda **kwargs: (_ for _ in ()).throw(RuntimeError("backend offline"))

    run_batch(namespace, [PromptItem(prompt_id=0, prompt="alpha")])

    assert any("backend offline" in error for error in st.errors)
    assert st.session_state.last_run_status["generation_error"] == "backend offline"
    assert st.session_state.send_busy is False
    failure_events = [event for event in events if event["event"] == "request_completed" and event.get("success") is False]
    assert failure_events
    assert "Traceback" in failure_events[-1]["traceback"]


def test_no_global_llama_cpp_fallback_path() -> None:
    checked = [
        Path("run_glass_skull.sh"),
        Path("glass_skull/llama_paths.py"),
        Path("scripts/setup_llama_cpp_glass.py"),
    ]

    for path in checked:
        source = path.read_text(encoding="utf-8")
        assert "/home/dsmason321/llama.cpp" not in source

    assert "managed/llama.cpp-glass/build/bin/llama-server" in Path("run_glass_skull.sh").read_text(encoding="utf-8")


def test_latest_run_artifacts_uses_summary_without_loading_artifact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import glass_skull.experiment_store as experiment_store

    exp_dir = tmp_path / "20260630_batch"
    exp_dir.mkdir()
    (exp_dir / "artifact.json").write_text("{this would fail if loaded", encoding="utf-8")
    (exp_dir / "summary.json").write_text(
        '{"run_id":"batch_test","mode":"Batch run","chat_backend":"llama.cpp","artifact_path":"%s"}'
        % str(exp_dir / "artifact.json"),
        encoding="utf-8",
    )
    monkeypatch.setattr(experiment_store, "EXPERIMENT_DIR", tmp_path)

    rows = experiment_store.latest_run_artifacts(limit=5)

    assert rows == [{
        "name": "20260630_batch",
        "path": str(exp_dir),
        "artifact_path": str(exp_dir / "artifact.json"),
        "run_id": "batch_test",
        "mode": "Batch run",
        "backend": "llama.cpp",
        "model": "",
        "created_at": "",
        "summary": {
            "run_id": "batch_test",
            "mode": "Batch run",
            "chat_backend": "llama.cpp",
            "artifact_path": str(exp_dir / "artifact.json"),
        },
    }]


def test_latest_saved_behavior_artifact_skips_oversized_autoload(tmp_path: Path) -> None:
    st = FakeStreamlit()
    artifact_path = tmp_path / "artifact.json"
    artifact_path.write_text("01234567890", encoding="utf-8")
    events: list[dict[str, Any]] = []
    namespace = {
        "Path": Path,
        "st": st,
        "AUTO_LOAD_ARTIFACT_MAX_BYTES": 10,
        "latest_run_artifacts": lambda limit=50: [{
            "run_id": "huge",
            "mode": "Batch run",
            "artifact_path": str(artifact_path),
        }],
        "load_run_artifact": lambda path: (_ for _ in ()).throw(AssertionError("oversized artifact should not be loaded")),
        "log_send_event": lambda event, **fields: events.append({"event": event, **fields}),
    }

    funcs = load_main_functions({"latest_saved_behavior_artifact"}, namespace)

    assert funcs["latest_saved_behavior_artifact"]() == {}
    assert events[0]["event"] == "artifact_autoload_skipped"
    assert events[0]["artifact_size_bytes"] == 11
