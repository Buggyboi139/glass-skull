from __future__ import annotations

import copy
from pathlib import Path

from glass_skull.activation_map import build_activation_map_payload
from glass_skull.activation_map_view import _legend_panel_html, activation_map_html
from glass_skull.run_artifacts import build_run_artifact, normalize_llama_trace


def _same_batch_compare_artifact() -> dict:
    prompts = []
    rows_by_prompt = {
        0: [
            {
                "layer": 0,
                "stream": "resid_pre",
                "token_index": 0,
                "token": "a0",
                "activation_norm": 1.0,
                "top_dims": [
                    {"dimension": 1, "activation": 1.0},
                    {"dimension": 2, "activation": 0.8},
                    {"dimension": 9, "activation": 0.05},
                    {"dimension": 6, "activation": 0.03},
                ],
            },
            {
                "layer": 1,
                "stream": "resid_pre",
                "token_index": 0,
                "token": "a1",
                "activation_norm": 1.2,
                "top_dims": [{"dimension": 3, "activation": 1.2}],
            },
        ],
        7: [
            {
                "layer": 0,
                "stream": "resid_pre",
                "token_index": 0,
                "token": "b0",
                "activation_norm": 1.1,
                "top_dims": [
                    {"dimension": 1, "activation": 1.1},
                    {"dimension": 4, "activation": 0.9},
                    {"dimension": 10, "activation": 0.04},
                    {"dimension": 6, "activation": 0.03},
                ],
            },
            {
                "layer": 1,
                "stream": "resid_pre",
                "token_index": 0,
                "token": "b1",
                "activation_norm": 1.4,
                "top_dims": [{"dimension": 5, "activation": 1.4}],
            },
        ],
    }
    for prompt_id, trace_rows in rows_by_prompt.items():
        prompts.append(
            {
                "prompt_id": prompt_id,
                "label": f"prompt-{prompt_id}",
                "prompt": f"Prompt {prompt_id}",
                "output": "ok",
                "trace_rows": normalize_llama_trace(
                    {
                        "activations": {"supported": True, "vectors": False, "n_embd": 16},
                        "layer_inputs": trace_rows,
                    },
                    prompt_id=prompt_id,
                    label=f"prompt-{prompt_id}",
                    metadata={"run_id": "same_batch_compare"},
                ),
            }
        )
    return build_run_artifact(
        run_id="same_batch_compare",
        mode="Batch run",
        backend="llama.cpp",
        model="local",
        prompts=prompts,
    )


def _multi_token_batch_artifact() -> dict:
    prompts = []
    dimensions_by_prompt_token = {
        0: {
            0: [1, 2],
            2: [21, 22],
        },
        7: {
            0: [1, 3],
            3: [31, 32],
        },
    }
    for prompt_id, tokens in dimensions_by_prompt_token.items():
        trace_rows = []
        for token_index, dimensions in tokens.items():
            for layer, dimension in enumerate(dimensions):
                trace_rows.append(
                    {
                        "layer": layer,
                        "stream": "resid_pre",
                        "token_index": token_index,
                        "token": f"p{prompt_id}-t{token_index}",
                        "activation_norm": 1.0 + (dimension / 100.0),
                        "top_dims": [{"dimension": dimension, "activation": 1.0 + (dimension / 100.0)}],
                    }
                )
        prompts.append(
            {
                "prompt_id": prompt_id,
                "label": f"prompt-{prompt_id}",
                "prompt": f"Prompt {prompt_id}",
                "output": "ok",
                "trace_rows": normalize_llama_trace(
                    {
                        "activations": {"supported": True, "vectors": False, "n_embd": 64},
                        "layer_inputs": trace_rows,
                    },
                    prompt_id=prompt_id,
                    label=f"prompt-{prompt_id}",
                    metadata={"run_id": "multi_token_batch"},
                ),
            }
        )
    return build_run_artifact(
        run_id="multi_token_batch",
        mode="Batch run",
        backend="llama.cpp",
        model="local",
        prompts=prompts,
    )


def test_batch_overlay_defaults_to_each_prompts_final_token() -> None:
    payload = build_activation_map_payload(
        _multi_token_batch_artifact(),
        {"model_name": "local", "layers": 2, "d_model": 64},
        visualization_mode="batch_overlay",
        selected_token=None,
    )

    assert {
        (path["promptId"], path["tokenIndex"])
        for path in payload["activationPaths"]
    } == {(0, 2), (7, 3)}
    assert payload["rendererOptions"]["selectedTokenId"] is None
    assert payload["rendererOptions"]["tokenSelectionMode"] == "final_prompt_token"
    assert payload["diagnostics"]["tokenSelectionMode"] == "final_prompt_token"
    assert {group["groupId"] for group in payload["nodeGroups"]} >= {"L0-N21", "L0-N31"}
    assert {group["groupId"] for group in payload["nodeGroups"]}.isdisjoint({"L0-N1"})


def test_batch_overlay_can_show_each_prompts_first_context_token() -> None:
    payload = build_activation_map_payload(
        _multi_token_batch_artifact(),
        {"model_name": "local", "layers": 2, "d_model": 64},
        visualization_mode="batch_overlay",
        selected_token=None,
        token_selection_mode="first_context_token",
    )

    assert {
        (path["promptId"], path["tokenIndex"])
        for path in payload["activationPaths"]
    } == {(0, 0), (7, 0)}
    assert payload["rendererOptions"]["selectedTokenId"] is None
    assert payload["rendererOptions"]["tokenSelectionMode"] == "first_context_token"
    assert payload["diagnostics"]["tokenSelectionMode"] == "first_context_token"
    assert {group["groupId"] for group in payload["nodeGroups"]} >= {"L0-N1"}
    assert {group["groupId"] for group in payload["nodeGroups"]}.isdisjoint({"L0-N21", "L0-N31"})


def test_batch_overlay_can_show_all_prompt_tokens_or_a_manual_token() -> None:
    artifact = _multi_token_batch_artifact()

    all_tokens = build_activation_map_payload(
        artifact,
        {"model_name": "local", "layers": 2, "d_model": 64},
        visualization_mode="batch_overlay",
        selected_token=None,
        token_selection_mode="all_prompt_tokens",
    )
    assert {
        (path["promptId"], path["tokenIndex"])
        for path in all_tokens["activationPaths"]
    } == {(0, 0), (0, 2), (7, 0), (7, 3)}
    colors_by_prompt = {}
    for path in all_tokens["activationPaths"]:
        colors_by_prompt.setdefault(path["promptId"], path["promptColor"])
        assert path["promptColor"] == colors_by_prompt[path["promptId"]]
    assert len(set(colors_by_prompt.values())) == 2
    assert all(point["promptColor"] == path["promptColor"] for path in all_tokens["activationPaths"] for point in path["points"])
    assert all(edge["promptColor"] == path["promptColor"] for path in all_tokens["activationPaths"] for edge in path["edges"])
    assert all_tokens["rendererOptions"]["selectedTokenId"] is None
    assert all_tokens["rendererOptions"]["tokenSelectionMode"] == "all_prompt_tokens"
    assert all_tokens["rendererOptions"]["individualTokenColors"] is False
    assert all_tokens["diagnostics"]["promptColorMode"] == "prompt_palette"

    token_zero = build_activation_map_payload(
        artifact,
        {"model_name": "local", "layers": 2, "d_model": 64},
        visualization_mode="batch_overlay",
        selected_token=0,
    )
    assert {
        (path["promptId"], path["tokenIndex"])
        for path in token_zero["activationPaths"]
    } == {(0, 0), (7, 0)}
    assert token_zero["rendererOptions"]["selectedTokenId"] == 0
    assert token_zero["rendererOptions"]["tokenSelectionMode"] == "specific_token"


def test_individual_token_colors_are_opt_in_for_all_prompt_tokens() -> None:
    artifact = _multi_token_batch_artifact()

    batch_overlay = build_activation_map_payload(
        artifact,
        {"model_name": "local", "layers": 2, "d_model": 64},
        visualization_mode="batch_overlay",
        selected_token=None,
        token_selection_mode="all_prompt_tokens",
        individual_token_colors=True,
    )

    assert {
        (path["promptId"], path["tokenIndex"])
        for path in batch_overlay["activationPaths"]
    } == {(0, 0), (0, 2), (7, 0), (7, 3)}
    assert len({path["promptColor"] for path in batch_overlay["activationPaths"]}) == 4
    assert batch_overlay["rendererOptions"]["individualTokenColors"] is True
    assert batch_overlay["diagnostics"]["promptColorMode"] == "path_palette"
    assert batch_overlay["promptLegendPanel"]["title"] == "Individual token colors"
    assert {
        (entry["promptId"], entry["tokenIndex"], entry["tokenText"])
        for entry in batch_overlay["promptLegendPanel"]["entries"]
    } == {
        (0, 0, "p0-t0"),
        (0, 2, "p0-t2"),
        (7, 0, "p7-t0"),
        (7, 3, "p7-t3"),
    }

    single_prompt = build_activation_map_payload(
        artifact,
        {"model_name": "local", "layers": 2, "d_model": 64},
        visualization_mode="single_prompt",
        selected_prompt=0,
        selected_token=None,
        token_selection_mode="all_prompt_tokens",
        individual_token_colors=True,
    )

    assert {
        (path["promptId"], path["tokenIndex"])
        for path in single_prompt["activationPaths"]
    } == {(0, 0), (0, 2)}
    assert len({path["promptColor"] for path in single_prompt["activationPaths"]}) == 2
    assert single_prompt["rendererOptions"]["individualTokenColors"] is True
    assert single_prompt["diagnostics"]["promptColorMode"] == "path_palette"


def test_individual_token_legend_prefers_prompt_pieces_over_numeric_token_ids() -> None:
    trace_rows = normalize_llama_trace(
        {
            "prompt": {
                "traces": [{
                    "tokens": [111, 222],
                    "pieces": [{"piece": "What"}, {"piece": " is"}],
                }]
            },
            "activations": {"supported": True, "vectors": False, "n_embd": 16},
            "layer_inputs": [
                {
                    "layer": 0,
                    "stream": "resid_pre",
                    "token_index": 0,
                    "token": 111,
                    "activation_norm": 1.0,
                    "top_dims": [{"dimension": 1, "activation": 1.0}],
                },
                {
                    "layer": 0,
                    "stream": "resid_pre",
                    "token_index": 1,
                    "token": 222,
                    "activation_norm": 1.0,
                    "top_dims": [{"dimension": 2, "activation": 1.0}],
                },
            ],
        },
        prompt_id=0,
        label="prompt-0",
        metadata={"run_id": "numeric_token_ids"},
    )
    artifact = build_run_artifact(
        run_id="numeric_token_ids",
        mode="Single message",
        backend="llama.cpp",
        model="local",
        prompts=[{
            "prompt_id": 0,
            "label": "prompt-0",
            "prompt": "What is",
            "output": "ok",
            "trace_rows": trace_rows,
        }],
    )

    payload = build_activation_map_payload(
        artifact,
        {"model_name": "local", "layers": 1, "d_model": 16},
        visualization_mode="single_prompt",
        token_selection_mode="all_prompt_tokens",
        individual_token_colors=True,
    )

    assert [entry["tokenText"] for entry in payload["promptLegendPanel"]["entries"]] == ["What", "is"]


def test_individual_token_legend_recovers_words_for_saved_numeric_token_artifacts() -> None:
    prompt = "What is the capital of Mongolia?"
    trace_rows = []
    token_ids = ["2", "3689", "563", "506", "5279", "529", "77669", "236881"]
    for token_index, token_id in enumerate(token_ids):
        trace_rows.append({
            "run_id": "saved_numeric_tokens",
            "batch_id": "batch-0",
            "prompt_id": 0,
            "label": "prompt-0",
            "layer": 0,
            "stream": "resid_pre",
            "component": "resid_pre",
            "token_index": token_index,
            "token_id": token_index,
            "token": token_id,
            "activation_norm": 1.0,
            "trace_available": True,
            "trace_source": "llama.cpp",
            "unavailable_reason": "",
            "top_dims": [{"dimension": token_index + 1, "activation": 1.0}],
            "vector": None,
            "nodes": [],
            "token_range": None,
            "node_range": None,
            "include_vectors_response": False,
            "n_embd": 16,
        })
    artifact = build_run_artifact(
        run_id="saved_numeric_tokens",
        mode="Single message",
        backend="llama.cpp",
        model="local",
        prompts=[{
            "prompt_id": 0,
            "label": "prompt-0",
            "prompt": prompt,
            "output": "ok",
            "trace_rows": trace_rows,
        }],
    )

    payload = build_activation_map_payload(
        artifact,
        {"model_name": "local", "layers": 1, "d_model": 16},
        visualization_mode="single_prompt",
        token_selection_mode="all_prompt_tokens",
        individual_token_colors=True,
    )
    entries_by_token = {
        entry["tokenIndex"]: entry["tokenText"]
        for entry in payload["promptLegendPanel"]["entries"]
    }

    assert entries_by_token[5] == "of"
    assert entries_by_token[6] == "Mongolia"
    assert entries_by_token[7] == "?"


def test_individual_token_legend_displays_color_token_word_order() -> None:
    payload = build_activation_map_payload(
        _multi_token_batch_artifact(),
        {"model_name": "local", "layers": 2, "d_model": 64},
        visualization_mode="batch_overlay",
        selected_token=None,
        token_selection_mode="all_prompt_tokens",
        individual_token_colors=True,
    )

    html = _legend_panel_html(payload)

    assert "Individual token colors" in html
    assert "data-token-index='2'" in html
    row_start = html.index("data-token-index='2'")
    swatch_at = html.index("gs-prompt-legend-swatch", row_start)
    token_at = html.index("Token 2", row_start)
    word_at = html.index("p0-t2", row_start)
    assert swatch_at < token_at < word_at


def test_all_prompt_tokens_caps_paths_and_removes_raw_vectors_from_path_nodes() -> None:
    prompts = []
    for prompt_id in range(2):
        trace_rows = []
        for token_index in range(3):
            trace_rows.append(
                {
                    "layer": 0,
                    "stream": "resid_pre",
                    "token_index": token_index,
                    "token": f"p{prompt_id}-t{token_index}",
                    "activation_norm": 1.0,
                    "vector": [float(token_index + prompt_id), 0.0, 0.0, 0.0],
                }
            )
        prompts.append(
            {
                "prompt_id": prompt_id,
                "label": f"prompt-{prompt_id}",
                "prompt": f"Prompt {prompt_id}",
                "output": "ok",
                "trace_rows": normalize_llama_trace(
                    {
                        "activations": {"supported": True, "vectors": True, "n_embd": 4},
                        "layer_inputs": trace_rows,
                    },
                    prompt_id=prompt_id,
                    label=f"prompt-{prompt_id}",
                    metadata={"run_id": "many_tokens"},
                ),
            }
        )
    artifact = build_run_artifact(
        run_id="many_tokens",
        mode="Batch run",
        backend="llama.cpp",
        model="local",
        prompts=prompts,
    )

    payload = build_activation_map_payload(
        artifact,
        {"model_name": "local", "layers": 1, "d_model": 4},
        visualization_mode="batch_overlay",
        selected_token=None,
        token_selection_mode="all_prompt_tokens",
        all_token_path_limit=3,
    )

    assert len(payload["activationPaths"]) == 3
    assert payload["diagnostics"]["tokenSelectionPathCountUncapped"] == 6
    assert payload["diagnostics"]["tokenSelectionPathCountRendered"] == 3
    assert payload["diagnostics"]["tokenSelectionPathLimit"] == 3
    assert payload["diagnostics"]["tokenSelectionCapped"] is True
    assert any("All prompt tokens capped" in warning for warning in payload["diagnostics"]["warnings"])
    assert all("vector" not in node for path in payload["activationPaths"] for node in path["nodes"])


def test_compare_prompt_payload_marks_unique_a_red_and_unique_b_purple_without_mutating_artifact() -> None:
    artifact = _same_batch_compare_artifact()
    original = copy.deepcopy(artifact)

    payload = build_activation_map_payload(
        artifact,
        {"model_name": "local", "layers": 2, "d_model": 16},
        visualization_mode="compare_prompts",
        selected_prompt=0,
        compare_prompt=7,
        top_k=5,
        compare_activation_threshold=0.20,
        compare_hide_common=False,
    )

    assert artifact == original
    compare = payload["comparePrompts"]
    assert compare["mode"] == "same_batch_prompt_compare"
    assert compare["selectedPromptId"] == 0
    assert compare["comparePromptId"] == 7
    assert compare["legend"] == [
        {"label": "Unique to Prompt A", "color": "#FF4D5E", "relation": "unique_to_a"},
        {"label": "Unique to Prompt B", "color": "#A855F7", "relation": "unique_to_b"},
        {"label": "Overlap", "color": "#72F2B6", "relation": "overlap"},
    ]
    assert "L0-N1" in {node["nodeId"] for node in compare["overlapNodes"]}
    assert "L0-N6" in {node["nodeId"] for node in compare["hiddenCommonBelowThreshold"]}
    assert "L0-N1" in compare["visibleCommonNodeIds"]
    assert "L0-N6" not in compare["visibleCommonNodeIds"]

    markers = compare["comparisonMarkers"]
    unique_a = [marker for marker in markers if marker["relation"] == "unique_to_a"]
    unique_b = [marker for marker in markers if marker["relation"] == "unique_to_b"]
    minor_a = [marker for marker in markers if marker["relation"] == "minor_unique_to_a"]
    minor_b = [marker for marker in markers if marker["relation"] == "minor_unique_to_b"]

    assert {marker["nodeId"] for marker in unique_a} >= {"L0-N2", "L1-N3"}
    assert {marker["nodeId"] for marker in unique_b} >= {"L0-N4", "L1-N5"}
    assert {node["nodeId"] for node in compare["minorUniqueToA"]} == {"L0-N9"}
    assert {node["nodeId"] for node in compare["minorUniqueToB"]} == {"L0-N10"}
    assert minor_a == []
    assert minor_b == []
    assert all(marker["markerColor"] == "#FF4D5E" for marker in [*unique_a, *minor_a])
    assert all(marker["markerColor"] == "#A855F7" for marker in [*unique_b, *minor_b])
    assert all(marker["promptRole"] == "A" for marker in [*unique_a, *minor_a])
    assert all(marker["promptRole"] == "B" for marker in [*unique_b, *minor_b])
    assert all(marker["isDelta"] is True for marker in markers)
    assert all(
        {"nodeId", "clusterId", "layer", "promptId", "activation", "normalizedActivation", "tags", "notes"}
        <= marker.keys()
        for marker in markers
    )


def test_compare_prompt_renderer_includes_red_purple_marker_legend_and_hover_fields() -> None:
    payload = build_activation_map_payload(
        _same_batch_compare_artifact(),
        {"model_name": "local", "layers": 2, "d_model": 16},
        visualization_mode="compare_prompts",
        selected_prompt=0,
        compare_prompt=7,
        top_k=4,
    )

    html = activation_map_html(payload)

    assert "drawComparisonMarkers" in html
    assert "#FF4D5E" in html
    assert "#A855F7" in html
    assert "Red = unique to Prompt A" in html
    assert "Purple = unique to Prompt B" in html
    assert "Comparison diff" in html
    assert "A-only" in html
    assert "B-only" in html
    assert "relation" in html
    assert "normalized_activation" in html
    assert "unique_to_a" in html
    assert "unique_to_b" in html


def test_compare_prompt_renderer_moves_prompt_hits_to_scrollable_box5_and_clamps_layer_markers() -> None:
    payload = build_activation_map_payload(
        _same_batch_compare_artifact(),
        {"model_name": "local", "layers": 2, "d_model": 16},
        visualization_mode="compare_prompts",
        selected_prompt=0,
        compare_prompt=7,
        top_k=4,
    )

    html = activation_map_html(payload)

    assert "function drawPromptHitsBox5" in html
    assert "drawPromptHitsBox5(rect)" in html
    assert "box5ScrollOffset" in html
    assert "Activation order" in html
    assert "Numeric order" in html
    assert "sourcePane: 'box5'" in html
    assert "const hitsTop = y + 238" not in html

    assert "function drawComparisonLayerMarkers" in html
    assert "drawComparisonLayerMarkers(layerBounds, selected.layerId, 1.18)" in html
    assert "bounds.left + size + 8" in html
    assert "bounds.right - size - 8" in html


def test_compare_prompt_renderer_has_non_overlapping_box4_third_row_and_copy_markdown_button() -> None:
    payload = build_activation_map_payload(
        _same_batch_compare_artifact(),
        {"model_name": "local", "layers": 2, "d_model": 16},
        visualization_mode="compare_prompts",
        selected_prompt=0,
        compare_prompt=7,
        top_k=4,
    )

    html = activation_map_html(payload)

    assert "const infoH = 250" in html
    assert "const box4RowStep = 15" in html
    assert "drawComparisonDiffSummary(content, y + 190)" in html
    assert "Copy MD" in html
    assert "function currentMapMarkdown" in html
    assert "# Glass Skull Map Selection" in html
    assert "## Selected node / group" in html
    assert "## Comparison diff" in html
    assert "## Prompt hits" in html
    assert "navigator.clipboard.writeText(markdown)" in html
    assert "replaceAll('|', '\\\\|')" in html
    assert "copyMapMarkdown: true" in html
    assert "function positionTooltip" in html
    assert "target?.sourcePane === 'box5'" in html
    assert "event.clientY - rect.top - tooltip.offsetHeight - 14" in html


def test_compare_hide_common_default_removes_all_shared_nodes_from_view() -> None:
    payload = build_activation_map_payload(
        _same_batch_compare_artifact(),
        {"model_name": "local", "layers": 2, "d_model": 16},
        visualization_mode="compare_prompts",
        selected_prompt=0,
        compare_prompt=7,
        top_k=5,
        compare_activation_threshold=0.20,
    )

    compare = payload["comparePrompts"]
    assert compare["hideCommon"] is True
    assert compare["visibleCommonNodeIds"] == []  # nothing shared is rendered
    assert "L0-N1" in {node["nodeId"] for node in compare["overlapNodes"]}  # counts still reported
    assert compare["counts"]["overlap"] > 0
    assert {row["relation"] for row in compare["legend"]} == {"unique_to_a", "unique_to_b"}
    # unique markers untouched by the toggle
    markers = compare["comparisonMarkers"]
    assert {marker["nodeId"] for marker in markers if marker["relation"] == "unique_to_a"} >= {"L0-N2", "L1-N3"}
    assert {marker["nodeId"] for marker in markers if marker["relation"] == "unique_to_b"} >= {"L0-N4", "L1-N5"}


def test_compare_prompt_threshold_filters_visible_unique_markers_and_common_background() -> None:
    payload = build_activation_map_payload(
        _same_batch_compare_artifact(),
        {"model_name": "local", "layers": 2, "d_model": 16},
        visualization_mode="compare_prompts",
        selected_prompt=0,
        compare_prompt=7,
        top_k=5,
        compare_activation_threshold=0.70,
        compare_hide_common=False,
    )

    compare = payload["comparePrompts"]
    markers = compare["comparisonMarkers"]

    assert compare["thresholdsUsed"]["normalizedActivation"] == 0.70
    assert {marker["nodeId"] for marker in markers if marker["relation"] == "unique_to_a"} == {"L1-N3"}
    assert {marker["nodeId"] for marker in markers if marker["relation"] == "unique_to_b"} == {"L1-N5"}
    assert "L0-N2" in {node["nodeId"] for node in compare["hiddenUniqueToA"]}
    assert "L0-N4" in {node["nodeId"] for node in compare["hiddenUniqueToB"]}
    assert "L0-N6" not in compare["visibleCommonNodeIds"]
    assert "L0-N1" in compare["visibleCommonNodeIds"]


def test_main_map_section_has_dedicated_comparer_tab_controls() -> None:
    main_source = Path("main.py").read_text(encoding="utf-8")

    assert 'st.tabs(["Map", "Comparer"])' in main_source
    assert 'key="map_compare_prompt_a_widget"' in main_source
    assert 'key="map_compare_prompt_b_widget"' in main_source
    assert "st.session_state.map_compare_prompt_a = compare_a_default" not in main_source
    assert "st.session_state.map_compare_prompt_b = compare_b_default" not in main_source
    assert 'key="map_compare_activation_threshold"' in main_source
    assert 'float(st.session_state.get("map_compare_activation_threshold", 0.20))' not in main_source
    assert "0.01," in main_source
    assert '"compare_activation_threshold": compare_activation_threshold' in main_source
    assert '"visualization_mode": "compare_prompts"' in main_source
    assert '"compare_prompt": compare_prompt_b' in main_source
    assert "compare_selection = render_activation_map(compare_payload" in main_source
    assert "handle_map_component_selection(compare_selection" in main_source
    assert '"glass-skull-map-node-send-to-steering"' in main_source
    assert "existing_targets.append(node_id)" in main_source
    assert "st.session_state.direct_steering_targets = next_targets" in main_source
    assert "return changed or target_changed" in main_source


def test_map_renderer_uses_node_tooltips_for_box1_path_points_and_comparer_markers() -> None:
    source = Path("glass_skull/activation_map_view.py").read_text(encoding="utf-8")

    assert "function nodeTooltipRows" in source
    assert "function nodeTooltipTitle" in source
    assert "tooltipHtml(nodeTooltipTitle(coord.point), nodeTooltipRows(coord.point" in source
    assert "tooltipHtml(nodeTooltipTitle(marker), nodeTooltipRows(marker" in source
    assert "sourcePane: 'box1-node'" in source


def test_map_renderer_exposes_node_context_menu_actions_for_map_and_comparer() -> None:
    source = Path("glass_skull/activation_map_view.py").read_text(encoding="utf-8")

    assert 'id="gs-map-context-menu"' in source
    assert "canvas.addEventListener('contextmenu'" in source
    assert "function showContextMenu" in source
    assert "function isNodeContextTarget" in source
    assert "Select node" in source
    assert "Copy node ID" in source
    assert "Send to steering" in source
    assert "const MAP_NODE_SEND_TO_STEERING = 'glass-skull-map-node-send-to-steering'" in source
    assert "sourcePane === 'comparison'" in source
    assert "publishMapNodeSelection(contextTarget, MAP_NODE_SEND_TO_STEERING)" in source
