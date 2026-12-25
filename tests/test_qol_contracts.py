from __future__ import annotations

import importlib
import json
import socket
import sys
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_run_artifact_counts_unavailable_rows_before_filtering() -> None:
    from glass_skull.run_artifacts import build_run_artifact

    artifact = build_run_artifact(
        run_id="mixed",
        mode="Batch run",
        backend="llama.cpp",
        model="local",
        prompts=[
            {
                "prompt_id": 0,
                "prompt": "hello",
                "trace_rows": [
                    {"trace_available": True, "layer": 0, "stream": "resid_pre", "activation_norm": 1.0},
                    {"trace_available": False, "unavailable_reason": "layer 1 missing"},
                ],
            }
        ],
    )

    assert artifact["summary"]["trace_row_count"] == 1
    assert artifact["summary"]["trace_unavailable_count"] == 1


def test_annotation_writes_refuse_corrupt_store(tmp_path: Path) -> None:
    from glass_skull.node_annotations import AnnotationStoreError, upsert_annotation

    path = tmp_path / "annotations.json"
    path.write_text("{not-json", encoding="utf-8")

    with pytest.raises(AnnotationStoreError):
        upsert_annotation(
            {"modelFingerprint": "fp", "modelName": "local", "backend": "llama.cpp"},
            layer=1,
            cluster_id="L1-N2",
            node_id="L1-N2",
            node_range=[2, 2],
            tags=["keep"],
            path=path,
        )

    assert path.read_text(encoding="utf-8") == "{not-json"


def test_chat_ids_do_not_collide_and_missing_chat_does_not_load_latest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import glass_skull.chat_store as chat_store

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 1, 2, 3, 4, 5, tzinfo=tz)

    monkeypatch.setattr(chat_store, "CHAT_DIR", tmp_path)
    monkeypatch.setattr(chat_store, "datetime", FixedDateTime)

    messages = [{"role": "user", "content": "same prompt"}]
    first = chat_store.save_chat(messages)
    second = chat_store.save_chat(messages)

    assert first is not None
    assert second is not None
    assert first != second
    assert len(list(tmp_path.glob("*.json"))) == 2
    assert chat_store.load_chat("missing") == []


def test_latest_chat_is_the_micro_workspaces_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import glass_skull.chat_store as chat_store

    monkeypatch.setattr(chat_store, "CHAT_DIR", tmp_path)
    chat_store.save_chat([{"role": "user", "content": "a micro run"}])
    # the later of the two by name: Micro's "Load latest chat" used to bring this one in
    lens = chat_store.save_chat([{"role": "user", "content": "zz a lens chat"}], label="Jacobian Lens chat", workspace="jlens")

    assert chat_store.load_chat()[0]["content"] == "a micro run"
    assert chat_store.load_chat(lens.stem)[0]["content"] == "zz a lens chat"

    older = json.loads(next(tmp_path.glob("*a_micro_run*.json")).read_text(encoding="utf-8"))
    del older["workspace"]
    (tmp_path / "99990101_000000_older.json").write_text(json.dumps({**older, "messages": [{"role": "user", "content": "from an older version"}]}), encoding="utf-8")
    assert chat_store.load_chat()[0]["content"] == "from an older version"


def test_llama_paths_honors_launcher_server_bin_env(monkeypatch: pytest.MonkeyPatch) -> None:
    import glass_skull.llama_paths as llama_paths

    monkeypatch.setenv("LLAMA_SERVER_BIN", "/tmp/launcher-llama-server")
    monkeypatch.delenv("GLASS_SKULL_LLAMA_SERVER", raising=False)
    reloaded = importlib.reload(llama_paths)

    assert str(reloaded.DEFAULT_LLAMA_SERVER) == "/tmp/launcher-llama-server"

    monkeypatch.delenv("LLAMA_SERVER_BIN", raising=False)
    importlib.reload(llama_paths)


def test_tokenize_response_normalizes_ids_string_pieces_and_byte_pieces() -> None:
    from glass_skull.llama_client import normalize_tokenize_response

    rows = normalize_tokenize_response({
        "tokens": [
            123,
            {"id": 456, "piece": " hello"},
            {"id": 789, "piece": [195]},
        ]
    })

    assert rows == [
        {"index": 0, "id": 123, "piece": "", "piece_bytes": [], "piece_display": ""},
        {"index": 1, "id": 456, "piece": " hello", "piece_bytes": [], "piece_display": " hello"},
        {"index": 2, "id": 789, "piece": "", "piece_bytes": [195], "piece_display": "bytes[195]"},
    ]


def test_tokenize_content_posts_llama_tokenize_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    import glass_skull.llama_client as llama_client

    captured: dict[str, object] = {}

    def fake_request(method: str, url: str, payload=None, timeout: float = 120.0, context: str = ""):
        captured.update({"method": method, "url": url, "payload": payload, "timeout": timeout, "context": context})
        return {"tokens": [{"id": 321, "piece": "payload"}]}

    monkeypatch.setattr(llama_client, "_request_json_object", fake_request)

    result = llama_client.tokenize_content("http://127.0.0.1:8080/v1", '{"prompt":"hi"}', timeout=7.0)

    assert captured["method"] == "POST"
    assert str(captured["url"]).endswith("/tokenize")
    assert captured["payload"] == {
        "content": '{"prompt":"hi"}',
        "add_special": False,
        "parse_special": True,
        "with_pieces": True,
    }
    assert captured["timeout"] == 7.0
    assert "token_rows" in result
    assert result["token_rows"][0]["id"] == 321


def test_tokenize_content_includes_resolved_router_model(monkeypatch: pytest.MonkeyPatch) -> None:
    import glass_skull.llama_client as llama_client

    captured: dict[str, object] = {}

    def fake_request(method: str, url: str, payload=None, timeout: float = 120.0, context: str = ""):
        captured.update({"method": method, "url": url, "payload": payload, "timeout": timeout, "context": context})
        return {"tokens": [{"id": 654, "piece": "router"}]}

    monkeypatch.setattr(llama_client, "_request_json_object", fake_request)
    monkeypatch.setattr(llama_client, "_resolve_model_id", lambda base_url, model_alias: "gemma4-31b-qat")

    result = llama_client.tokenize_content(
        "http://127.0.0.1:8080/v1",
        '{"prompt":"hi"}',
        model_alias="local",
        timeout=7.0,
    )

    assert captured["payload"] == {
        "content": '{"prompt":"hi"}',
        "add_special": False,
        "parse_special": True,
        "with_pieces": True,
        "model": "gemma4-31b-qat",
    }
    assert "token_rows" in result
    assert result["token_rows"][0]["id"] == 654


def test_map_annotation_widget_uses_separate_widget_state_key() -> None:
    source = Path("main.py").read_text(encoding="utf-8")

    assert '"map_annotation_selected_group": ""' in source
    assert 'widget_key = "map_annotation_selected_group_widget"' in source
    assert "key=widget_key" in source
    assert 'key="map_annotation_selected_group",' not in source


def test_chat_completion_observes_primary_and_fallback_payloads(monkeypatch: pytest.MonkeyPatch) -> None:
    import glass_skull.llama_client as llama_client

    calls: list[dict[str, object]] = []
    observed: list[dict[str, object]] = []

    def fake_request(method: str, url: str, payload=None, timeout: float = 300.0):
        calls.append({"method": method, "url": url, "payload": payload})
        if url.endswith("/v1/chat/completions"):
            return {"choices": [{"message": {"content": ""}}]}
        return {"content": "fallback response"}

    monkeypatch.setattr(llama_client, "_request_json", fake_request)
    monkeypatch.setattr(llama_client, "_resolve_model_id", lambda base_url, model_alias: "model-a")

    output = llama_client.chat_completion(
        "http://127.0.0.1:8080",
        "hi",
        max_new_tokens=16,
        temperature=0.25,
        messages=[{"role": "user", "content": "hi"}],
        model_alias="model-a",
        request_observer=observed.append,
    )

    assert output == "fallback response"
    assert [entry["endpoint"] for entry in observed] == ["/v1/chat/completions", "/completion"]
    assert observed[0]["payload"]["messages"][-1] == {"role": "user", "content": "hi"}
    assert observed[0]["payload"]["model"] == "model-a"
    assert observed[1]["payload"]["prompt"].endswith("Assistant:")
    assert [call["method"] for call in calls] == ["POST", "POST"]


def test_batch_runs_record_trace_provenance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import glass_skull.fuzzing as fuzzing
    from glass_skull.prompt_loader import PromptItem

    def fake_experiment_dir(name: str) -> Path:
        path = tmp_path / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    monkeypatch.setattr(fuzzing, "create_experiment_dir", fake_experiment_dir)
    monkeypatch.setattr(fuzzing, "chat_completion", lambda *args, **kwargs: "ok")
    monkeypatch.setattr(
        fuzzing,
        "trace_glass_prompt",
        lambda *args, **kwargs: {
            "layer_inputs": [
                {"layer": 0, "stream": "resid_pre", "token_index": 0, "activation_norm": 1.0}
            ]
        },
    )

    result = fuzzing.run_fuzz_experiment(
        name="batch",
        prompts=[PromptItem(prompt_id=0, prompt="hello")],
        chat_backend="llama.cpp",
        trace_enabled=True,
        llama_url="http://local",
        run_id="batch-run",
        mode="Batch run",
    )

    assert result["artifact"]["summary"]["trace_provenance"] == "post_generation_diagnostic"
    assert result["summary"]["report_path"].endswith("report.md")


def test_batch_runs_forward_request_observer_for_tokenizer_payload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import glass_skull.fuzzing as fuzzing
    from glass_skull.prompt_loader import PromptItem

    observed: list[dict[str, object]] = []

    def fake_experiment_dir(name: str) -> Path:
        path = tmp_path / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def fake_chat_completion(*args, **kwargs):
        request_observer = kwargs.get("request_observer")
        assert callable(request_observer)
        request_observer({
            "endpoint": "/v1/chat/completions",
            "payload": {"messages": [{"role": "user", "content": args[1]}]},
        })
        return "ok"

    monkeypatch.setattr(fuzzing, "create_experiment_dir", fake_experiment_dir)
    monkeypatch.setattr(fuzzing, "chat_completion", fake_chat_completion)

    fuzzing.run_fuzz_experiment(
        name="batch",
        prompts=[PromptItem(prompt_id=7, prompt="tokenize this batch prompt")],
        chat_backend="llama.cpp",
        trace_enabled=False,
        llama_url="http://local",
        run_id="batch-run",
        mode="Batch run",
        request_observer=observed.append,
    )

    assert observed == [{
        "endpoint": "/v1/chat/completions",
        "payload": {"messages": [{"role": "user", "content": "tokenize this batch prompt"}]},
        "prompt_id": 7,
        "prompt": "tokenize this batch prompt",
    }]


def test_requests_name_the_server_that_never_answers() -> None:
    from glass_skull import llama_client

    with socket.create_server(("127.0.0.1", 0)) as silent:
        url = f"http://127.0.0.1:{silent.getsockname()[1]}"
        # it takes the connection and says nothing; this used to read "timed out"
        for ask in (llama_client.get_glass_info, llama_client.list_model_items):
            with pytest.raises(llama_client.ServerNoAnswer, match=f"No answer from {url}.* within 0.2 seconds"):
                ask(url, timeout=0.2)
    with pytest.raises(llama_client.ServerNoAnswer, match=f"Request failed for {url}.*refused"):
        llama_client.chat_completion(url, "hi", model_alias="model-a")


@pytest.mark.parametrize("silent", ["chat", "trace"])
def test_batch_stops_asking_a_server_that_does_not_answer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, silent: str) -> None:
    import glass_skull.fuzzing as fuzzing
    from glass_skull.llama_client import ServerNoAnswer
    from glass_skull.prompt_loader import PromptItem

    asked: list[tuple[str, str]] = []

    def request(kind: str, prompt: str, answer: object) -> object:
        asked.append((kind, prompt))
        if kind == silent and prompt == "two":
            raise ServerNoAnswer("No answer from http://local within 300 seconds")
        return answer

    monkeypatch.setattr(fuzzing, "create_experiment_dir", lambda name: tmp_path)
    monkeypatch.setattr(fuzzing, "chat_completion", lambda url, prompt, **kwargs: request("chat", prompt, "ok"))
    monkeypatch.setattr(fuzzing, "trace_glass_prompt", lambda url, prompt, **kwargs: request("trace", prompt, {
        "layer_inputs": [{"layer": 0, "stream": "resid_pre", "token_index": 0, "activation_norm": 1.0}]
    }))

    result = fuzzing.run_fuzz_experiment(
        name="batch",
        prompts=[PromptItem(prompt_id=index, prompt=prompt) for index, prompt in enumerate(["one", "two", "three", "four"])],
        chat_backend="llama.cpp",
        trace_enabled=True,
        llama_url="http://local",
    )

    # each of those waits is five minutes: one is enough
    assert sum(1 for kind, _ in asked if kind == silent) == 2
    records = result["records"]
    if silent == "chat":
        assert [record["output"] for record in records] == ["ok", "", "", ""]
        assert "within 300 seconds" in records[1]["error"]
        assert all("Not sent" in record["error"] for record in records[2:])
        assert result["summary"]["error_count"] == 3
    else:
        assert [record["output"] for record in records] == ["ok"] * 4
        assert [bool(record["trace_error"]) for record in records] == [False, True, True, True]
        assert result["summary"]["error_count"] == 0


def test_main_source_keeps_current_ui_shape_and_uses_current_contracts() -> None:
    main_source = Path("main.py").read_text(encoding="utf-8")
    component_source = Path("glass_skull/components/activation_map/index.html").read_text(encoding="utf-8")

    assert "local_steering_supported = True" not in main_source
    assert "direct_activation_steering_supported(" in main_source
    assert "trace_vectors_supported(trace_plan" in main_source
    assert "Default max new tokens" not in main_source
    assert "Default temperature" not in main_source
    assert "Default map top K" not in main_source
    assert 'sourcePane") not in {"box1", "box1-node", "box2", "comparison"}' in main_source
    assert '"glass-skull-map-node-send-to-steering"' in main_source
    assert "data.sourcePane !== 'box1' && data.sourcePane !== 'box1-node' && data.sourcePane !== 'box2' && data.sourcePane !== 'comparison'" in component_source
    assert "data.type !== MAP_NODE_SELECTED && data.type !== MAP_NODE_SEND_TO_STEERING" in component_source
    assert "write_run_report(exp_path" not in main_source
    assert "managed_backend_process_model_path(st.session_state.llama_server_bin)" in main_source


def test_map_batch_history_appends_snapshots_and_resets_to_newest() -> None:
    from glass_skull.ui_local import append_map_batch_history, map_batch_navigation_state

    state: dict[str, object] = {"map_batch_history": [], "map_batch_index": -1}
    first = {
        "run_id": "single_20260629T120000Z_aaaaaaaa",
        "created_at": "2026-06-29T12:00:00+00:00",
        "prompts": [{"prompt": "first prompt"}],
        "summary": {"prompt_count": 1},
    }
    second = {
        "run_id": "batch_20260629T120100Z_bbbbbbbb",
        "created_at": "2026-06-29T12:01:00+00:00",
        "prompts": [{"prompt": "second prompt"}, {"prompt": "third prompt"}],
        "summary": {"prompt_count": 2},
    }

    append_map_batch_history(state, first)
    append_map_batch_history(state, second)
    first["prompts"][0]["prompt"] = "mutated after capture"

    nav = map_batch_navigation_state(state)

    assert nav["total"] == 2
    assert nav["index"] == 1
    assert nav["artifact"]["run_id"] == second["run_id"]
    assert state["map_batch_history"][0]["artifact"]["prompts"][0]["prompt"] == "first prompt"


def test_map_batch_history_moves_between_batches_and_clamps_edges() -> None:
    from glass_skull.ui_local import append_map_batch_history, map_batch_navigation_state, move_map_batch_history

    state: dict[str, object] = {"map_batch_history": [], "map_batch_index": -1}
    for index in range(3):
        append_map_batch_history(
            state,
            {
                "run_id": f"run-{index}",
                "created_at": f"2026-06-29T12:0{index}:00+00:00",
                "prompts": [{"prompt": f"prompt {index}"}],
                "summary": {"prompt_count": 1},
            },
        )

    assert map_batch_navigation_state(state)["run_id"] == "run-2"
    move_map_batch_history(state, -1)
    assert map_batch_navigation_state(state)["run_id"] == "run-1"
    move_map_batch_history(state, -5)
    oldest = map_batch_navigation_state(state)
    assert oldest["run_id"] == "run-0"
    assert oldest["can_previous"] is False
    assert oldest["can_next"] is True
    move_map_batch_history(state, 99)
    newest = map_batch_navigation_state(state)
    assert newest["run_id"] == "run-2"
    assert newest["can_previous"] is True
    assert newest["can_next"] is False


def test_map_batch_history_seeds_missing_current_artifact_as_newest() -> None:
    from glass_skull.ui_local import append_map_batch_history, map_batch_navigation_state, seed_map_batch_history

    state: dict[str, object] = {"map_batch_history": [], "map_batch_index": -1}
    append_map_batch_history(
        state,
        {
            "run_id": "saved-run",
            "created_at": "2026-06-29T12:00:00+00:00",
            "prompts": [{"prompt": "saved prompt"}],
            "summary": {"prompt_count": 1},
        },
    )

    seed_map_batch_history(
        state,
        {
            "run_id": "current-run",
            "created_at": "2026-06-29T12:01:00+00:00",
            "prompts": [{"prompt": "first current"}, {"prompt": "second current"}],
            "summary": {"prompt_count": 2},
        },
    )

    nav = map_batch_navigation_state(state)

    assert nav["total"] == 2
    assert nav["run_id"] == "current-run"
    assert nav["index"] == 1
    assert nav["prompt_count_label"] == "2 prompts"


def test_map_batch_navigation_metadata_uses_timestamp_short_run_id_count_and_excerpt() -> None:
    from glass_skull.ui_local import append_map_batch_history, map_batch_navigation_state

    state: dict[str, object] = {"map_batch_history": [], "map_batch_index": -1}
    append_map_batch_history(
        state,
        {
            "run_id": "batch_20260629T120100Z_12345678",
            "created_at": "2026-06-29T12:01:00+00:00",
            "prompts": [{"prompt": "This is a long prompt that should be shortened for the navigation controls."}],
            "summary": {"prompt_count": 4},
        },
    )

    nav = map_batch_navigation_state(state, excerpt_limit=24)

    assert nav["label"] == "Batch 1 / 1"
    assert nav["timestamp"] == "2026-06-29 12:01:00 UTC"
    assert nav["short_run_id"] == "12345678"
    assert nav["prompt_count_label"] == "4 prompts"
    assert nav["first_prompt_excerpt"] == "This is a long prompt..."


def test_main_map_data_source_has_batch_navigation_controls_outside_renderer() -> None:
    main_source = Path("main.py").read_text(encoding="utf-8")
    renderer_source = Path("glass_skull/activation_map_view.py").read_text(encoding="utf-8")

    assert 'st.subheader("Map Data")' in main_source
    assert "← Previous Batch" in main_source
    assert "Next Batch →" in main_source
    assert "Batch {nav['index'] + 1} / {nav['total']}" in main_source
    assert "selected_map_artifact" in main_source
    assert "cached_map_payload_and_html(selected_map_artifact" in main_source
    assert "← Previous Batch" not in renderer_source
    assert "Next Batch →" not in renderer_source


def test_tokenization_panel_is_between_run_and_map_sections() -> None:
    main_source = Path("main.py").read_text(encoding="utf-8")

    run_index = main_source.index("render_run_section(active_backend")
    token_index = main_source.index("render_tokenization_panel(active_backend)")
    map_index = main_source.index("render_map_section(summary, local_context, local_glass_info)")

    assert run_index < token_index < map_index


def test_launcher_starts_llama_with_reasoning_disabled_by_default() -> None:
    launcher_source = Path("run_glass_skull.sh").read_text(encoding="utf-8")
    handoff_source = Path("LLM.txt").read_text(encoding="utf-8")

    assert "LLAMA_REASONING" not in launcher_source
    assert "LLAMA_REASONING_BUDGET" not in launcher_source
    assert "--reasoning off" in launcher_source
    assert "--reasoning-budget 0" in launcher_source
    assert "--reasoning off" in handoff_source
    assert "--reasoning-budget 0" in handoff_source


def test_smoke_check_uses_temp_data_by_default_and_launcher_can_skip() -> None:
    config_source = Path("glass_skull/config.py").read_text(encoding="utf-8")
    smoke_source = Path("smoke_check.py").read_text(encoding="utf-8")
    launcher_source = Path("run_glass_skull.sh").read_text(encoding="utf-8")

    assert "GLASS_SKULL_DATA_DIR" in config_source
    assert "GLASS_SKULL_SMOKE_REAL_DATA" in smoke_source
    assert "tempfile.mkdtemp" in smoke_source
    assert "SKIP_SMOKE_CHECK" in launcher_source
    assert "SKIP_PIP_INSTALL" in launcher_source


def test_launcher_does_not_require_network_for_existing_venv_startup() -> None:
    launcher_source = Path("run_glass_skull.sh").read_text(encoding="utf-8")

    assert "venv_created=0" in launcher_source
    assert "Python environment already exists; skipping requirement install" in launcher_source
    assert "python -m pip install --upgrade pip" not in launcher_source


def test_launcher_runs_streamlit_headless_to_avoid_duplicate_browser_windows() -> None:
    launcher_source = Path("run_glass_skull.sh").read_text(encoding="utf-8")

    assert 'STREAMLIT_SERVER_HEADLESS="${STREAMLIT_SERVER_HEADLESS:-true}"' in launcher_source
    assert '--server.headless "$STREAMLIT_SERVER_HEADLESS"' in launcher_source


def test_app_is_started_on_the_dark_base_its_page_is_drawn_for() -> None:
    launcher_source = Path("run_glass_skull.sh").read_text(encoding="utf-8")

    assert launcher_source.index("export STREAMLIT_THEME_BASE=dark") < launcher_source.index("streamlit run main.py")
    assert "streamlit run main.py --theme.base dark" in Path("README.md").read_text(encoding="utf-8")
