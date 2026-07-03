from __future__ import annotations

from pathlib import Path


def touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


def test_router_preset_uses_only_real_base_models_from_best(tmp_path: Path) -> None:
    from glass_skull.router_models import build_router_presets, render_router_preset_ini

    best = tmp_path / "Best"
    main_31b = touch(best / "gemma-4-31B-it-qat-uncensored-heretic-Q4_0.gguf")
    draft_31b = touch(best / "gemma-4-31B-it-qat-q4_0-unquantized-assistant-Q8_0.gguf")
    qwen = touch(best / "Qwen3.6-35B-heretic-MTP-Q4_K_S.gguf")
    touch(best / "Gemma-4-31B-eagle3Q8.gguf")
    touch(best / "mmproj-F16-35b.gguf")
    touch(best / "A-gemma-4-26B-assistant-Q8_W.gguf")

    presets = build_router_presets(best)
    aliases = [preset.alias for preset in presets]

    assert "gemma4-31b-qat-mtp" in aliases
    assert "gemma4-31b-qat" in aliases
    assert "qwen3-6-35b-heretic-mtp-q4-k-s" in aliases
    assert all("assistant" not in alias for alias in aliases)
    assert all("mmproj" not in alias for alias in aliases)
    assert all("eagle" not in alias for alias in aliases)

    mtp = next(preset for preset in presets if preset.alias == "gemma4-31b-qat-mtp")
    no_mtp = next(preset for preset in presets if preset.alias == "gemma4-31b-qat")
    assert mtp.model_path == main_31b
    assert mtp.draft_model_path == draft_31b
    assert no_mtp.model_path == main_31b
    assert no_mtp.draft_model_path is None

    ini = render_router_preset_ini(presets)
    assert "[gemma4-31b-qat-mtp]" in ini
    assert f"model = {main_31b}" in ini
    assert f"model-draft = {draft_31b}" in ini
    assert f"model = {qwen}" in ini
    assert "[gemma-4-31b-it-qat-q4-0-unquantized-assistant-q8-0]" not in ini


def test_check_server_preserves_router_model_items(monkeypatch) -> None:
    from glass_skull import llama_client

    calls: list[str] = []

    def fake_request_json(method: str, url: str, **kwargs):
        calls.append(url)
        if url.endswith("/v1/models"):
            return {
                "data": [
                    {"id": "gemma4-31b-qat-mtp", "status": {"value": "loaded"}},
                    {"id": "qwen3-6-35b-heretic-mtp-q4-k-s", "status": {"value": "unloaded"}},
                ]
            }
        if "/glass-skull/info" in url:
            return {
                "model": {
                    "id": "gemma4-31b-qat-mtp",
                    "path": "/models/gemma-31b.gguf",
                },
                "capabilities": {"trace": {"activations": {"supported": True}}},
            }
        raise AssertionError(url)

    monkeypatch.setattr(llama_client, "_request_json", fake_request_json)

    status = llama_client.check_server("http://127.0.0.1:8080", model_alias="local")

    assert status.online is True
    assert status.models == ["gemma4-31b-qat-mtp", "qwen3-6-35b-heretic-mtp-q4-k-s"]
    assert [item["id"] for item in status.model_items] == status.models
    assert any(url.endswith("/glass-skull/info?model=gemma4-31b-qat-mtp") for url in calls)


def test_router_model_selection_skips_default_placeholder() -> None:
    from glass_skull.router_models import select_router_model_id

    items = [
        {"id": "default", "status": {"value": "loaded"}},
        {"id": "gemma4-31b-qat-mtp", "status": {"value": "unloaded"}},
        {"id": "qwen3-6-35b-heretic-mtp-q4-k-s", "status": {"value": "loaded"}},
    ]

    assert select_router_model_id(items) == "qwen3-6-35b-heretic-mtp-q4-k-s"
    assert select_router_model_id([{"id": "default"}]) is None
    assert select_router_model_id([{"id": "default"}, {"id": "gemma4-31b-qat"}]) == "gemma4-31b-qat"


def test_check_server_skips_default_router_placeholder(monkeypatch) -> None:
    from glass_skull import llama_client

    calls: list[str] = []

    def fake_request_json(method: str, url: str, **kwargs):
        calls.append(url)
        if url.endswith("/v1/models"):
            return {
                "data": [
                    {"id": "default", "status": {"value": "loaded"}},
                    {"id": "gemma4-31b-qat-mtp", "status": {"value": "unloaded"}},
                ]
            }
        if url.endswith("/glass-skull/info?model=gemma4-31b-qat-mtp"):
            return {
                "model": {"id": "gemma4-31b-qat-mtp", "path": "/models/gemma-31b.gguf"},
                "capabilities": {"trace": {"activations": {"supported": True}}},
            }
        raise AssertionError(url)

    monkeypatch.setattr(llama_client, "_request_json", fake_request_json)

    status = llama_client.check_server("http://127.0.0.1:8080", model_alias="local")

    assert status.glass_available is True
    assert any(url.endswith("/glass-skull/info?model=gemma4-31b-qat-mtp") for url in calls)
    assert not any(url.endswith("/glass-skull/info?model=default") for url in calls)


def test_launcher_defaults_to_generated_router_preset() -> None:
    source = Path("run_glass_skull.sh").read_text(encoding="utf-8")

    assert 'LLAMA_ROUTER_MODE="${LLAMA_ROUTER_MODE:-1}"' in source
    assert 'LLAMA_MODEL_PATH="${LLAMA_MODEL_PATH:-}"' in source
    assert "scripts/build_router_models.py" in source
    assert "--models-preset" in source
    assert "--models-max" in source


def test_launcher_verifier_uses_router_model_selector() -> None:
    source = Path("run_glass_skull.sh").read_text(encoding="utf-8")

    assert "select_router_model_id" in source
    assert "timeout=300.0" in source


def test_launcher_kills_router_process_group_on_exit() -> None:
    source = Path("run_glass_skull.sh").read_text(encoding="utf-8")

    assert "stop_llama_cpp()" in source
    assert "setsid \"$server_bin\"" in source
    assert "ps -o pgid= -p \"$pid\"" in source
    assert "kill -- \"-$pgid\"" in source


def test_app_has_no_hardcoded_default_gguf_path() -> None:
    import glass_skull.config as config

    assert config.DEFAULT_GGUF_MODEL_PATH is None
    assert config.default_gguf_model_path_text() == ""


def test_settings_use_router_model_dropdown() -> None:
    source = Path("main.py").read_text(encoding="utf-8")

    assert 'st.selectbox("Model"' in source
    assert "Refresh models" in source
    assert "get_glass_info(st.session_state.llama_url, model_alias=selected_model_alias" in source
    assert 'st.text_input("GGUF model path"' not in source


def test_settings_cache_router_model_dropdown_items() -> None:
    source = Path("main.py").read_text(encoding="utf-8")

    assert '"router_model_items": []' in source
    assert "cache_router_model_items(st.session_state" in source
    assert "cached_router_model_items(st.session_state)" in source
    assert "status_model_items or cached_router_model_items(st.session_state)" in source
    assert "list_model_items(st.session_state.llama_url" not in source
    assert '"router_model_items": None' not in source


def test_map_token_dropdown_has_final_and_all_token_modes() -> None:
    source = Path("main.py").read_text(encoding="utf-8")

    assert '"map_token_selection_mode": "final_prompt_token"' in source
    assert "Final token per prompt" in source
    assert "First context token" in source
    assert "All prompt tokens" in source
    assert '"token_selection_mode": st.session_state.map_token_selection_mode' in source
