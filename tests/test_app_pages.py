"""The app's pages, run through Streamlit's AppTest against a stand-in for the
patched llama.cpp server, with what each click asked the server for."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
import streamlit
from streamlit.testing.v1 import AppTest

from glass_skull import activation_graft, llama_client, ui_settings
from glass_skull.config import DATA_DIR

MAIN = Path(__file__).resolve().parent.parent / "main.py"


class FakeServer:
    """Stands in for llama_client._request_text, the way out for every JSON request."""

    def __init__(self) -> None:
        self.models = {"model-a": {"layers": 12, "width": 16}, "model-b": {"layers": 8, "width": 24}}
        self.loaded = "model-a"
        self.weights = "v1"
        self.reply = "plain words come out"
        self.steered_reply = "steered words come out"
        self.errors: dict[str, Exception] = {}  # by path, or by the model an info request names
        self.requests: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, method: str, url: str, payload: dict[str, Any] | None = None, timeout: float = 120.0) -> str:
        parts = urlsplit(url)
        body = payload or {}
        model = parse_qs(parts.query).get("model", [""])[0]
        self.requests.append((parts.path, body))
        for key in (parts.path, model):
            if key in self.errors:
                raise self.errors[key]
        return json.dumps(self.answer(parts.path, model, body))

    def answer(self, path: str, model: str, body: dict[str, Any]) -> dict[str, Any]:
        if path == "/v1/models":
            return {"data": [{"id": name, "status": {"value": "loaded" if name == self.loaded else "unloaded"}} for name in self.models]}
        if path == "/glass-skull/info":
            self.loaded = model or self.loaded
            return {
                "model": {"id": self.loaded, "path": f"/models/{self.loaded}-{self.weights}.gguf"},
                "layers": self.models[self.loaded]["layers"],
                "embedding_width": self.models[self.loaded]["width"],
                "capabilities": {
                    "trace": {"layer_inputs": {"supported": True, "vectors": True}},
                    "direct_activation_steering": {"supported": True},
                    "activation_patch": {"supported": True},
                    "jacobian_lens": {"supported": True},
                },
            }
        if path in ("/v1/chat/completions", "/completion"):
            text = self.steered_reply if (body.get("glass_skull") or {}).get("direct_activation_steering", {}).get("targets") else self.reply
            return {"content": text} if path == "/completion" else {"choices": [{"message": {"role": "assistant", "content": text}}]}
        if path == "/glass-skull/trace":
            width = self.models[self.loaded]["width"]
            words = body["prompt"].split()
            return {
                "supported": True,
                "prompt": {"n_tokens_total": len(words)},
                "layer_inputs": [
                    {"layer": layer, "stream": "resid_pre", "token_index": index, "token": word, "activation_norm": 4.0, "vector": [1.0] * width}
                    for layer in body["layers"] for index, word in enumerate(words)
                ],
            }
        if path == "/glass-skull/lens":
            return {"supported": True, "attached": False, "path": "", "layers": []}
        if path == "/glass-skull/lens/direction":
            return {"vector": [1.0] + [0.0] * (self.models[self.loaded]["width"] - 1)}
        raise AssertionError(f"unexpected request: {path}")

    def count(self, path: str) -> int:
        return sum(1 for asked, _ in self.requests if asked == path)


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> FakeServer:
    assert DATA_DIR.name.startswith("glass-skull-tests-")
    shutil.rmtree(DATA_DIR, ignore_errors=True)
    fake = FakeServer()
    monkeypatch.setattr(llama_client, "_request_text", fake)
    return fake


def open_app() -> AppTest:
    app = AppTest.from_file(str(MAIN), default_timeout=20).run()
    assert not app.exception
    return app


def widget(items: Any, label: str) -> Any:
    return next(item for item in items if item.label == label)


def go_to(app: AppTest, tab: str) -> None:
    widget(app.segmented_control, "Workspace").set_value(tab).run()


def send(app: AppTest, prompt: str) -> None:
    widget(app.text_input, "Send a local prompt").set_value(prompt)
    widget(app.button, "Send").click().run()


def texts(items: Any) -> str:
    return "\n".join(str(item.value) for item in items)


# choosing a model


def test_model_that_fails_to_load_leaves_the_page_on_the_one_in_use(server: FakeServer) -> None:
    server.errors["model-b"] = RuntimeError("HTTP 500: model failed to load")
    app = open_app()

    # before, the page asked the server for it again on every rerun and never settled
    widget(app.selectbox, "Active model").select("model-b").run()

    assert not app.exception
    assert app.session_state["llama_model_alias"] == "model-a"
    assert widget(app.selectbox, "Active model").value == "model-a"
    assert widget(app.selectbox, "Model").value == "model-a"
    assert "model-b" in texts(app.error) and "model failed to load" in texts(app.error)
    assert server.count("/glass-skull/info") == 1

    server.errors.clear()
    widget(app.selectbox, "Active model").select("model-b").run()
    assert app.session_state["llama_model_alias"] == "model-b"
    assert not app.error


@pytest.mark.parametrize("dropdown", ["Active model", "Model"])
def test_model_can_be_changed_with_a_map_on_the_page(server: FakeServer, dropdown: str) -> None:
    app = open_app()
    for alias in ("model-b", "model-a"):
        send(app, "hello there")
        assert widget(app.selectbox, "Prompt")  # the map's own controls
        widget(app.selectbox, dropdown).select(alias).run()

        assert not app.exception and not app.error
        assert app.session_state["llama_model_alias"] == alias
        assert app.session_state["llama_model_path"] == f"/models/{alias}-v1.gguf"
        assert widget(app.selectbox, "Active model").value == alias
        assert widget(app.selectbox, "Model").value == alias
        # what the server just said about the model is kept, not thrown away
        assert app.session_state["llama_status"].glass_info["model"]["id"] == alias
        assert app.session_state["last_behavior_artifact"] is None


def test_refresh_models_clears_the_map_when_the_server_has_other_weights(server: FakeServer) -> None:
    app = open_app()
    widget(app.button, "Refresh models").click().run()
    send(app, "hello there")
    server.weights = "v2"

    widget(app.button, "Refresh models").click().run()

    assert not app.exception
    assert app.session_state["server_check_status"].startswith("Server: online")
    assert app.session_state["last_behavior_artifact"] is None


# runs


def test_run_is_reported_and_stored_under_its_own_prompt(server: FakeServer) -> None:
    app = open_app()
    send(app, "first prompt")
    assert "Trace captured." in texts(app.success)

    def stored_prompt() -> str:
        return app.session_state["last_behavior_artifact"]["prompts"][0]["prompt"]

    server.errors["/glass-skull/trace"] = RuntimeError("trace failed")
    send(app, "second prompt")
    assert stored_prompt() == "second prompt"
    assert "trace failed" in texts(app.warning)
    assert "Trace captured." not in texts(app.success)

    widget(app.toggle, "Trace prompt").set_value(False).run()
    send(app, "third prompt")
    assert stored_prompt() == "third prompt"

    widget(app.toggle, "Trace prompt").set_value(True).run()
    server.errors = {"/v1/chat/completions": RuntimeError("generation failed")}
    send(app, "fourth prompt")
    assert stored_prompt() == "fourth prompt"
    assert "generation failed" in texts(app.error)
    assert "Trace captured." not in texts(app.success)  # nothing was traced


def test_batch_keeps_its_replies_when_only_tracing_fails(server: FakeServer) -> None:
    server.errors["/glass-skull/trace"] = RuntimeError("HTTP 404: this server has no trace endpoint")
    app = open_app()
    widget(app.segmented_control, "Mode").set_value("Batch run").run()
    widget(app.text_area, "Prompts, one per line").set_value("one\ntwo").run()
    widget(app.button, "Run 2 prompts").click().run()

    assert not app.exception
    assert "2/2 prompts succeeded" in app.session_state["chat_messages"][-1]["content"]
    assert "plain words come out" in app.session_state["chat_messages"][-1]["content"]
    status = app.session_state["last_run_status"]
    assert status["generation_error"] is None
    assert status["trace_captured"] is False
    assert "2/2 prompts have no trace" in status["trace_error"] and "no trace endpoint" in status["trace_error"]
