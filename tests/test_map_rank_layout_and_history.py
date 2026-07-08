import json

from glass_skull.activation_map import build_activation_map_payload
from glass_skull.ui_local import (
    append_map_batch_history,
    map_batch_navigation_state,
    move_map_batch_history,
)


def _vector_artifact(run_id: str = "run-rank") -> dict:
    def row(layer: int, vector: list[float]) -> dict:
        return {
            "layer": layer,
            "prompt_id": 0,
            "batch_id": "b0",
            "token_index": 0,
            "token": "hi",
            "prompt_text": "test prompt",
            "vector": vector,
            "n_embd": len(vector),
            "trace_available": True,
        }

    return {
        "run_id": run_id,
        "backend": "llama.cpp",
        "created_at": "2026-07-07T00:00:00+00:00",
        "summary": {"prompt_count": 1, "trace_row_count": 2, "trace_supported": True},
        "prompts": [
            {
                "prompt_id": 0,
                "batch_id": "b0",
                "prompt": "test prompt",
                "trace_rows": [
                    row(0, [0.5, -9.0, 3.0, 0.1]),
                    row(1, [7.0, 0.2, -1.0, 4.0]),
                ],
            }
        ],
    }


def test_rank_layout_orders_layer_nodes_by_activation_strength() -> None:
    payload = build_activation_map_payload(_vector_artifact(), {}, top_k=4)

    assert payload["rendererOptions"]["nodeLayout"] == "activation_rank"
    layer0 = sorted(
        (g for g in payload["nodeGroups"] if g["layerId"] == "L0"),
        key=lambda g: g["yPosition"],
    )
    activations = [g["activationValue"] for g in layer0]
    assert activations == sorted(activations, reverse=True)
    assert layer0[0]["nodeId"] == "L0-N1"  # |-9.0| is the strongest dimension

    group_y = {g["nodeId"]: g["yPosition"] for g in payload["nodeGroups"]}
    for path in payload["activationPaths"]:
        for point in path["points"]:
            assert abs(point["y"] - group_y[point["nodeId"]]) < 1e-9


def test_dimension_layout_keeps_dimension_indexed_positions() -> None:
    payload = build_activation_map_payload(_vector_artifact(), {}, top_k=4, node_layout="dimension")

    assert payload["rendererOptions"]["nodeLayout"] == "dimension"
    group = next(g for g in payload["nodeGroups"] if g["nodeId"] == "L0-N1")
    assert abs(group["yPosition"] - max(0.04, min(0.96, 1 / 3))) < 1e-9


def test_path_backed_history_entries_evict_and_reload_from_disk(tmp_path) -> None:
    state: dict[str, object] = {"map_batch_history": [], "map_batch_index": -1}

    first = _vector_artifact("run-first")
    first_path = tmp_path / "first" / "artifact.json"
    first_path.parent.mkdir()
    first_path.write_text(json.dumps(first), encoding="utf-8")

    append_map_batch_history(state, first, artifact_path=str(first_path))
    append_map_batch_history(state, _vector_artifact("run-second"))

    history = state["map_batch_history"]
    assert history[0]["artifact"] is None  # evicted: reloadable from disk
    assert isinstance(history[1]["artifact"], dict)

    move_map_batch_history(state, -1)
    nav = map_batch_navigation_state(state)
    assert nav["run_id"] == "run-first"
    assert nav["artifact"]["prompts"][0]["prompt"] == "test prompt"
    assert nav["prompt_count_label"] == "1 prompt"


def test_path_backed_history_survives_missing_file(tmp_path) -> None:
    state: dict[str, object] = {"map_batch_history": [], "map_batch_index": -1}
    append_map_batch_history(
        state,
        _vector_artifact("run-gone"),
        artifact_path=str(tmp_path / "missing" / "artifact.json"),
    )
    append_map_batch_history(state, _vector_artifact("run-live"))
    move_map_batch_history(state, -1)

    nav = map_batch_navigation_state(state)
    assert nav["run_id"] == "run-gone"
    assert nav["artifact"] == {}
    assert nav["prompt_count_label"] == "1 prompt"
    assert nav["first_prompt_excerpt"] == "test prompt"
