from __future__ import annotations

from pathlib import Path

import pytest

from glass_skull.activation_map import build_activation_map_payload
from glass_skull.activation_patch import (
    PATCH_MODES,
    build_activation_patch_backend_payload,
    build_activation_patch_recipe,
    validate_activation_patch_recipe,
)
from glass_skull.llama_paths import GLASS_SKULL_ROOT, MANAGED_LLAMA_CPP_DIR
from glass_skull.reports import render_run_report_markdown
from glass_skull.run_artifacts import build_run_artifact, normalize_llama_trace


ACTIVATION_PATCH_SOURCES = [
    "src/llama-ext.h",
    "src/llama-graph.h",
    "src/llama-graph.cpp",
    "src/llama-context.cpp",
    "tools/server/server-task.h",
    "tools/server/server-task.cpp",
    "tools/server/server-schema.cpp",
    "tools/server/server-context.cpp",
]
SERVER_PATCH_MODES = "zero|scale|add_delta|replace|blend"


def test_activation_map_marks_vector_backed_nodes_as_high_confidence_real_vectors() -> None:
    trace_rows = normalize_llama_trace(
        {
            "activations": {"supported": True, "vectors": True, "n_embd": 4},
            "layer_inputs": [
                {
                    "layer": 0,
                    "stream": "resid_pre",
                    "token_index": 0,
                    "token": "a",
                    "activation_norm": 3.0,
                    "top_dims": [{"dimension": 1, "activation": 2.0}],
                    "vector": [0.2, 2.0, -1.0, 0.1],
                }
            ],
        },
        prompt_id=0,
        label="prompt-0",
        metadata={"run_id": "vector-map"},
    )
    artifact = build_run_artifact(
        run_id="vector-map",
        mode="trace",
        backend="llama.cpp",
        model="local",
        prompts=[{"prompt_id": 0, "prompt": "a", "trace_rows": trace_rows}],
    )

    payload = build_activation_map_payload(artifact, {"model_name": "local", "layers": 1, "d_model": 4})

    group = payload["nodeGroups"][0]
    details = payload["selectedNodeDetails"]["selected"]
    assert payload["dataMode"] == "real_vectors"
    assert group["dataMode"] == "real_vectors"
    assert group["sourceFields"][0] == "vector"
    assert group["confidenceLabel"] == "high"
    assert group["traceSource"] == "llama.cpp"
    assert group["approximationReason"] == ""
    assert group["confidence"] >= 0.9
    assert details["data_mode"] == "real_vectors"
    assert details["trace_source"] == "llama.cpp"
    assert details["confidence_label"] == "high"


def test_activation_map_marks_top_dims_only_nodes_as_approximate() -> None:
    trace_rows = normalize_llama_trace(
        {
            "activations": {"supported": True, "vectors": False, "n_embd": 4},
            "layer_inputs": [
                {
                    "layer": 0,
                    "stream": "resid_pre",
                    "token_index": 0,
                    "token": "a",
                    "activation_norm": 3.0,
                    "top_dims": [{"dimension": 1, "activation": 2.0}],
                }
            ],
        },
        prompt_id=0,
        label="prompt-0",
        metadata={"run_id": "approx-map"},
    )
    artifact = build_run_artifact(
        run_id="approx-map",
        mode="trace",
        backend="llama.cpp",
        model="local",
        prompts=[{"prompt_id": 0, "prompt": "a", "trace_rows": trace_rows}],
    )

    payload = build_activation_map_payload(artifact, {"model_name": "local", "layers": 1, "d_model": 4})

    group = payload["nodeGroups"][0]
    assert payload["dataMode"] == "top_dims_approx"
    assert group["dataMode"] == "top_dims_approx"
    assert group["confidenceLabel"] == "approximate"
    assert group["approximationReason"]
    assert group["confidence"] < 0.6


def test_compare_prompt_payload_surfaces_vector_confidence_mode() -> None:
    prompts = []
    for prompt_id, vector in [(0, [2.0, 0.1, 0.0]), (1, [0.1, 3.0, 0.0])]:
        rows = normalize_llama_trace(
            {
                "activations": {"supported": True, "vectors": True, "n_embd": 3},
                "layer_inputs": [
                    {
                        "layer": 0,
                        "stream": "resid_pre",
                        "token_index": 0,
                        "activation_norm": max(abs(value) for value in vector),
                        "vector": vector,
                    }
                ],
            },
            prompt_id=prompt_id,
            label=f"prompt-{prompt_id}",
            metadata={"run_id": "compare-vectors"},
        )
        prompts.append({"prompt_id": prompt_id, "prompt": f"p{prompt_id}", "trace_rows": rows})
    artifact = build_run_artifact(
        run_id="compare-vectors",
        mode="trace",
        backend="llama.cpp",
        model="local",
        prompts=prompts,
    )

    payload = build_activation_map_payload(
        artifact,
        {"model_name": "local", "layers": 1, "d_model": 3},
        visualization_mode="compare_prompts",
        selected_prompt=0,
        compare_prompt=1,
        top_k=1,
    )

    markers = payload["comparePrompts"]["comparisonMarkers"]
    assert markers
    assert {marker["dataMode"] for marker in markers} == {"real_vectors"}
    assert {marker["confidenceLabel"] for marker in markers} == {"high"}
    assert all(marker["approximationReason"] == "" for marker in markers)


def test_activation_patch_backend_payload_uses_glass_skull_contract_and_source_vector_rules() -> None:
    source_artifact = build_run_artifact(
        run_id="source",
        mode="trace",
        backend="llama.cpp",
        model="local",
        prompts=[
            {
                "prompt_id": 0,
                "prompt": "source prompt",
                "trace_rows": [
                    {
                        "run_id": "source",
                        "prompt_id": 0,
                        "layer": 12,
                        "stream": "resid_pre",
                        "token_index": 0,
                        "vector": [0.1, 0.2],
                        "trace_available": True,
                    }
                ],
            }
        ],
    )

    zero_recipe = build_activation_patch_recipe(
        name="zero-node",
        source_run_id="source",
        target_run_id="target",
        layer=12,
        token_start=0,
        token_end=4,
        mode="zero",
        strength=0.5,
        node_start=285,
        node_end=285,
    )
    zero_payload = build_activation_patch_backend_payload(zero_recipe)
    assert zero_payload == {
        "glass_skull": {
            "activation_patch": {
                "enabled": True,
                "patches": zero_recipe["patches"],
                "source_vectors": [],
            }
        }
    }

    for mode in ("zero", "scale", "add_delta"):
        recipe = {**zero_recipe, "patches": [{**zero_recipe["patches"][0], "mode": mode}]}
        validate_activation_patch_recipe(recipe)
        build_activation_patch_backend_payload(recipe)

    for mode in ("replace", "blend"):
        recipe = {**zero_recipe, "patches": [{**zero_recipe["patches"][0], "mode": mode}]}
        with pytest.raises(RuntimeError, match="source activation vectors"):
            build_activation_patch_backend_payload(recipe, {})
        payload = build_activation_patch_backend_payload(recipe, source_artifact)
        patch = payload["glass_skull"]["activation_patch"]
        assert patch["source_vectors"][0]["layer"] == 12
        assert patch["source_vectors"][0]["stream"] == "resid_pre"
        assert patch["source_vectors"][0]["vector"] == [0.1, 0.2]


def test_run_report_includes_patch_recipe_and_vector_confidence() -> None:
    artifact = build_run_artifact(
        run_id="patched",
        mode="Patched run",
        backend="llama.cpp",
        model="local",
        prompts=[],
        summary={"trace_source": "llama.cpp", "data_mode": "real_vectors", "confidence": "high"},
    )
    recipe = build_activation_patch_recipe(
        source_run_id="source",
        target_run_id="patched",
        layer=1,
        token_start=0,
        token_end=0,
        mode="zero",
        strength=1.0,
        node_start=2,
        node_end=2,
    )
    markdown = render_run_report_markdown(
        artifact,
        extra={
            "patch_recipe": recipe,
            "patch_comparison": {
                "baseline_output": "baseline",
                "patched_output": "patched",
                "changed": True,
            },
        },
    )

    assert "## Activation Patch" in markdown
    assert "- Patch mode: zero" in markdown
    assert "- Data mode: real_vectors" in markdown
    assert "- Confidence: high" in markdown
    assert "## Patched vs Baseline" in markdown
    assert "baseline" in markdown
    assert "patched" in markdown


def _patch_series_sources() -> dict[str, str]:
    """What the llama.cpp patches add to each file, less what a later patch takes out again."""
    added: dict[str, list[str]] = {}
    patches = sorted((GLASS_SKULL_ROOT / "patches" / "llama.cpp-glass").glob("*.patch"))
    assert patches
    for patch in patches:
        path, in_hunk = "", False
        for line in patch.read_text(encoding="utf-8").split("\n"):
            if line.startswith("diff --git "):
                path, in_hunk = line.rsplit(" b/", 1)[1], False
            elif line.startswith("@@"):
                in_hunk = True
            elif in_hunk and line.startswith("+"):
                added.setdefault(path, []).append(line[1:])
            elif in_hunk and line.startswith("-") and line[1:] in added.get(path, []):
                added[path].remove(line[1:])
    return {path: "\n".join(lines) for path, lines in added.items()}


def _assert_activation_patch_contract(sources: dict[str, str]) -> None:
    source_text = "\n".join(sources[path] for path in ACTIVATION_PATCH_SOURCES)

    assert "glass_skull.activation_patch" in source_text
    assert "LLAMA_ACTIVATION_PATCH_MODE_ZERO" in source_text
    assert "LLAMA_ACTIVATION_PATCH_MODE_SCALE" in source_text
    assert "LLAMA_ACTIVATION_PATCH_MODE_ADD_DELTA" in source_text
    assert "LLAMA_ACTIVATION_PATCH_MODE_REPLACE" in source_text
    assert "LLAMA_ACTIVATION_PATCH_MODE_BLEND" in source_text
    assert "glass_skull_activation_patch_multiplier" in source_text
    assert "glass_skull_activation_patch_bias" in source_text
    assert "cur = cur * multiplier + bias" in source_text
    assert '{"request", "glass_skull.activation_patch"}' in source_text
    assert f'"{SERVER_PATCH_MODES}"' in source_text


def test_llama_cpp_patch_series_adds_activation_patch_contract() -> None:
    _assert_activation_patch_contract(_patch_series_sources())
    assert sorted(SERVER_PATCH_MODES.split("|")) == sorted(PATCH_MODES)


def test_managed_llama_cpp_sources_expose_activation_patch_contract() -> None:
    if not MANAGED_LLAMA_CPP_DIR.exists():
        pytest.skip(
            f"no managed llama.cpp checkout at {MANAGED_LLAMA_CPP_DIR}; "
            "scripts/setup_llama_cpp_glass.py makes it"
        )
    _assert_activation_patch_contract(
        {path: (MANAGED_LLAMA_CPP_DIR / path).read_text(encoding="utf-8") for path in ACTIVATION_PATCH_SOURCES}
    )
