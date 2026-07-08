from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from math import ceil, sqrt
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .experiment_store import latest_run_artifacts, load_run_artifact
from .node_annotations import compact_annotation_match, get_annotations_for_node, load_annotations, model_fingerprint


VISUALIZATION_MODES = {"single_prompt", "batch_overlay", "aggregate_heatmap", "compare_prompts"}
DATA_MODES = {"real_vectors", "top_dims_approx", "scalar_layer_summary", "aggregated", "unavailable"}
DEFAULT_TOP_K = 8
PROMPT_PATH_PALETTE = (
    {"name": "cyan", "color": "#62E4FF", "rgb": [98, 228, 255]},
    {"name": "amber", "color": "#FFC857", "rgb": [255, 200, 87]},
    {"name": "violet", "color": "#B7A4FF", "rgb": [183, 164, 255]},
    {"name": "mint", "color": "#72F2B6", "rgb": [114, 242, 182]},
    {"name": "rose", "color": "#FF8DB3", "rgb": [255, 141, 179]},
    {"name": "sky", "color": "#7EB6FF", "rgb": [126, 182, 255]},
    {"name": "lime", "color": "#D4F75F", "rgb": [212, 247, 95]},
    {"name": "coral", "color": "#FF9B73", "rgb": [255, 155, 115]},
    {"name": "indigo", "color": "#8EA0FF", "rgb": [142, 160, 255]},
    {"name": "gold", "color": "#FFE27A", "rgb": [255, 226, 122]},
)
PROMPT_LEGEND_LIMIT = 10
PROMPT_REUSE_OPACITIES = (1.0, 0.82, 0.68, 0.56)
PROMPT_REUSE_DASHES = ([], [12, 6], [4, 5], [14, 4, 4, 4])
ALL_PROMPT_TOKEN_PATH_LIMIT = 120
COMPARE_UNIQUE_A_COLOR = "#FF4D5E"
COMPARE_UNIQUE_A_RGB = [255, 77, 94]
COMPARE_UNIQUE_B_COLOR = "#A855F7"
COMPARE_UNIQUE_B_RGB = [168, 85, 247]
COMPARE_OVERLAP_COLOR = "#72F2B6"
COMPARE_OVERLAP_RGB = [114, 242, 182]
COMPARE_MINOR_NORMALIZED_THRESHOLD = 0.10
COMPARE_DEFAULT_NORMALIZED_THRESHOLD = 0.20
BOX2_ARRANGEMENT_MODES = (
    "position_order",
    "activation_desc",
    "activation_asc",
    "cluster_id",
    "node_range",
    "annotated_first",
)
BOX2_ARRANGEMENT_LABELS = {
    "position_order": "Position order",
    "activation_desc": "Activation desc",
    "activation_asc": "Activation asc",
    "cluster_id": "Cluster ID",
    "node_range": "Node range",
    "annotated_first": "Annotated first",
}
PROMPT_LEVEL_HITS_AGGREGATED_REASON = "Prompt-level hits unavailable because this trace is aggregated."


@dataclass
class ActivationNode:
    run_id: str
    batch_id: str | None
    prompt_id: Any
    token_id: int | None
    layer: int
    node_id: str
    cluster_id: int | str | None
    activation: float
    normalized_activation: float
    node_range: list[int] | None
    token_text: str
    source_fields: list[str]
    confidence: float
    mode: str
    y: float = 0.5
    prompt_label: str = ""
    prompt_text: str = ""
    prompt_preview_list: list[str] = field(default_factory=list)
    prompt_observations: list[dict[str, Any]] = field(default_factory=list)
    source_row_index: int | None = None
    vector: np.ndarray | list[float] | None = None
    real: bool = True
    trace_source: str = ""


@dataclass
class ActivationEdge:
    run_id: str
    batch_id: str | None
    prompt_id: Any
    token_id: int | None
    from_layer: int
    to_layer: int
    from_node_id: str
    to_node_id: str
    weight: float
    method: str
    confidence: float
    prompt_text: str = ""


@dataclass
class ActivationPath:
    run_id: str
    batch_id: str | None
    prompt_id: Any
    token_id: int | None
    nodes: list[ActivationNode]
    edges: list[ActivationEdge]
    path_confidence: float
    prompt_text: str = ""
    branches: list[ActivationNode] = field(default_factory=list)


@dataclass
class ActivationMap:
    mode: str
    run_id: str
    model: str
    layer_count: int
    prompt_count: int
    batch_count: int
    selected_prompt_id: Any
    selected_batch_id: str | None
    selected_token_id: int | None
    token_selection_mode: str
    paths: list[ActivationPath]
    heatmap: list[dict[str, Any]]
    diagnostics: dict[str, Any]
    nodes: list[ActivationNode] = field(default_factory=list)
    render_bounds: RenderLayerBounds | None = None


@dataclass(frozen=True)
class RenderLayerBounds:
    first_layer: int
    last_layer: int
    layer_count: int
    layer_ids: list[int]
    source: str
    warnings: list[str]


def _int_or_none(value: Any) -> int | None:
    # pd.isna is far too slow for the per-element call volume here; a NaN is
    # the only "missing" scalar that survives float()/int() conversion.
    try:
        if value != value:
            return None
    except Exception:
        pass
    try:
        return int(value)
    except Exception:
        return None


def _float_or_zero(value: Any) -> float:
    try:
        result = float(value)
    except Exception:
        return 0.0
    return result if result == result else 0.0


def _preview(value: Any, limit: int = 72) -> str:
    text = str(value or "").replace("\n", " ").strip()
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _prompt_preview(value: Any, limit: int = 260) -> str:
    text = str(value or "").replace("\n", " ").strip()
    if not text:
        return ""
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _prompt_legend_label(value: Any) -> str:
    return str(value or "").replace("\n", " ").strip()


def _string_id(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def _normalized_path(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    try:
        return str(Path(text).expanduser().resolve(strict=False))
    except Exception:
        return text


def _paths_match(left: Any, right: Any) -> bool:
    left_text = _normalized_path(left)
    right_text = _normalized_path(right)
    return bool(left_text and right_text and left_text == right_text)


def _backend_model_path(info: dict[str, Any] | None) -> str:
    if not isinstance(info, dict):
        return ""
    model = info.get("model") if isinstance(info.get("model"), dict) else {}
    for source in (model, info):
        for key in ("path", "model_path", "modelPath"):
            value = source.get(key)
            if value:
                return str(value)
    return ""


def _backend_model_name(info: dict[str, Any] | None) -> str:
    if not isinstance(info, dict):
        return ""
    model = info.get("model") if isinstance(info.get("model"), dict) else {}
    for source in (model, info):
        for key in ("id", "name", "model", "model_name", "modelName"):
            value = source.get(key)
            if value:
                return str(value)
    return ""


def _layer_ids_from_requested_summary(summary: dict[str, Any] | None) -> list[int]:
    if not isinstance(summary, dict):
        return []
    layers = summary.get("layers")
    if isinstance(layers, list):
        ids = [
            _int_or_none(item.get("layer") if isinstance(item, dict) else item)
            for item in layers
        ]
        return sorted({layer for layer in ids if layer is not None and layer >= 0})
    count = _positive_count(layers)
    if count is not None:
        return list(range(count))
    return []


def _layer_range_fields(prefix: str, layer_ids: list[int]) -> dict[str, Any]:
    if not layer_ids:
        return {
            f"{prefix}MinLayer": None,
            f"{prefix}MaxLayer": None,
            f"{prefix}LayerCount": 0,
        }
    return {
        f"{prefix}MinLayer": min(layer_ids),
        f"{prefix}MaxLayer": max(layer_ids),
        f"{prefix}LayerCount": len(layer_ids),
    }


def _prompt_sort_key(value: Any) -> tuple[int, int | str]:
    text = _string_id(value)
    if text.lstrip("-").isdigit():
        return (0, int(text))
    return (1, text)


def _prompt_style(prompt_id: Any, index: int) -> dict[str, Any]:
    palette_index = index % len(PROMPT_PATH_PALETTE)
    cycle = index // len(PROMPT_PATH_PALETTE)
    palette_item = PROMPT_PATH_PALETTE[palette_index]
    return {
        "promptColor": palette_item["color"],
        "promptRgb": palette_item["rgb"],
        "promptColorName": palette_item["name"],
        "promptColorIndex": palette_index,
        "promptColorCycle": cycle,
        "promptOpacity": PROMPT_REUSE_OPACITIES[min(cycle, len(PROMPT_REUSE_OPACITIES) - 1)],
        "promptDash": PROMPT_REUSE_DASHES[min(cycle, len(PROMPT_REUSE_DASHES) - 1)],
        "promptKey": _string_id(prompt_id),
    }


def _build_prompt_color_plan(mode: str, prompt_ids: list[Any]) -> dict[str, Any]:
    unique_by_key = {
        _string_id(prompt_id): prompt_id
        for prompt_id in prompt_ids
        if prompt_id is not None and _string_id(prompt_id) != ""
    }
    ordered_prompt_ids = [unique_by_key[key] for key in sorted(unique_by_key, key=_prompt_sort_key)]
    if mode == "aggregate_heatmap":
        color_mode = "aggregate"
        color_count = 0
        ordered_prompt_ids = []
    elif mode in {"batch_overlay", "compare_prompts"} and len(ordered_prompt_ids) > 1:
        color_mode = "prompt_palette"
        color_count = len(ordered_prompt_ids)
    else:
        color_mode = "single"
        color_count = len(ordered_prompt_ids)
    styles_by_prompt = {
        _string_id(prompt_id): _prompt_style(prompt_id, index)
        for index, prompt_id in enumerate(ordered_prompt_ids)
    }
    entries = [
        {
            "promptId": prompt_id,
            **styles_by_prompt[_string_id(prompt_id)],
        }
        for prompt_id in ordered_prompt_ids
    ]
    return {
        "mode": color_mode,
        "count": color_count,
        "paletteSize": len(PROMPT_PATH_PALETTE),
        "colorsReused": color_mode == "prompt_palette" and color_count > len(PROMPT_PATH_PALETTE),
        "entries": entries,
        "stylesByPrompt": styles_by_prompt,
    }


def _style_for_prompt(prompt_styles: dict[str, dict[str, Any]], prompt_id: Any) -> dict[str, Any]:
    return dict(prompt_styles.get(_string_id(prompt_id), _prompt_style(prompt_id, 0)))


def _trace_identity_key(batch_id: Any, prompt_id: Any, token_id: Any) -> str:
    return ":".join([_string_id(batch_id), _string_id(prompt_id), _string_id(_int_or_none(token_id))])


def _trace_identity_style(
    styles: dict[str, dict[str, Any]],
    *,
    batch_id: Any,
    prompt_id: Any,
    token_id: Any,
) -> dict[str, Any]:
    identity_key = _trace_identity_key(batch_id, prompt_id, token_id)
    return dict(styles.get(identity_key) or styles.get(_string_id(prompt_id)) or _prompt_style(prompt_id, 0))


def _style_for_trace_item(styles: dict[str, dict[str, Any]], item: dict[str, Any]) -> dict[str, Any]:
    return _trace_identity_style(
        styles,
        batch_id=item.get("batchId", item.get("batch_id")),
        prompt_id=item.get("promptId", item.get("prompt_id")),
        token_id=item.get("tokenIndex", item.get("tokenId", item.get("token_id"))),
    )


def _style_for_node(styles: dict[str, dict[str, Any]], node: ActivationNode) -> dict[str, Any]:
    return _trace_identity_style(
        styles,
        batch_id=node.batch_id,
        prompt_id=node.prompt_id,
        token_id=node.token_id,
    )


def _style_for_edge(styles: dict[str, dict[str, Any]], edge: ActivationEdge) -> dict[str, Any]:
    return _trace_identity_style(
        styles,
        batch_id=edge.batch_id,
        prompt_id=edge.prompt_id,
        token_id=edge.token_id,
    )


def _style_for_path(styles: dict[str, dict[str, Any]], path: ActivationPath) -> dict[str, Any]:
    return _trace_identity_style(
        styles,
        batch_id=path.batch_id,
        prompt_id=path.prompt_id,
        token_id=path.token_id,
    )


def _path_token_text(path: ActivationPath) -> str:
    return next((node.token_text for node in path.nodes if node.token_text), "")


def _looks_like_numeric_token(value: Any) -> bool:
    text = str(value or "").strip()
    return bool(text) and text.lstrip("-").isdigit()


def _prompt_word_tokens(prompt_text: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", prompt_text or "")


def _prompt_word_for_numeric_token(prompt_text: str, token_index: int | None, rendered_token_indices: list[int]) -> str:
    if token_index is None:
        return ""
    prompt_tokens = _prompt_word_tokens(prompt_text)
    if not prompt_tokens:
        return ""
    ordered_indices = sorted(set(rendered_token_indices))
    leading_special_tokens = max(0, len(ordered_indices) - len(prompt_tokens)) if ordered_indices and ordered_indices[0] == 0 else 0
    prompt_token_index = token_index - leading_special_tokens
    if 0 <= prompt_token_index < len(prompt_tokens):
        return prompt_tokens[prompt_token_index]
    if leading_special_tokens == 0 and 0 <= token_index < len(prompt_tokens):
        return prompt_tokens[token_index]
    return ""


def _legend_token_text_for_path(path: ActivationPath, rendered_token_indices: list[int]) -> str:
    token_text = _path_token_text(path)
    if not _looks_like_numeric_token(token_text):
        return token_text
    return _prompt_word_for_numeric_token(path.prompt_text, path.token_id, rendered_token_indices) or token_text


def _build_path_color_plan(
    mode: str,
    token_selection_mode: str,
    paths: list[ActivationPath],
    *,
    individual_token_colors: bool = False,
) -> dict[str, Any]:
    if individual_token_colors and mode in {"single_prompt", "batch_overlay"} and token_selection_mode == "all_prompt_tokens" and paths:
        entries = []
        styles_by_path: dict[str, dict[str, Any]] = {}
        token_indices_by_prompt: dict[str, list[int]] = {}
        for path in paths:
            if path.token_id is None:
                continue
            prompt_key = ":".join([_string_id(path.batch_id), _string_id(path.prompt_id)])
            token_indices_by_prompt.setdefault(prompt_key, []).append(path.token_id)
        for index, path in enumerate(paths):
            key = _trace_identity_key(path.batch_id, path.prompt_id, path.token_id)
            style = _prompt_style(key, index)
            prompt_key = ":".join([_string_id(path.batch_id), _string_id(path.prompt_id)])
            raw_token_text = _path_token_text(path)
            token_text = _legend_token_text_for_path(path, token_indices_by_prompt.get(prompt_key, []))
            styles_by_path[key] = style
            entries.append({
                "pathId": f"{path.batch_id}-{path.prompt_id}-{path.token_id}-path",
                "batchId": path.batch_id,
                "promptId": path.prompt_id,
                "tokenId": path.token_id,
                "tokenIndex": path.token_id,
                "token": raw_token_text,
                "tokenText": token_text,
                "tokenRaw": raw_token_text,
                "promptText": path.prompt_text,
                "promptPreview": _prompt_preview(path.prompt_text),
                **style,
            })
        return {
            "mode": "path_palette",
            "count": len(entries),
            "paletteSize": len(PROMPT_PATH_PALETTE),
            "colorsReused": len(entries) > len(PROMPT_PATH_PALETTE),
            "entries": entries,
            "stylesByPrompt": styles_by_path,
        }
    return _build_prompt_color_plan(mode, [path.prompt_id for path in paths])


def _legend_entries(
    entries: list[dict[str, Any]],
    activation_paths: list[dict[str, Any]],
    batches: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    prompt_text: dict[str, str] = {}
    for item in [*batches, *activation_paths]:
        key = _string_id(item.get("promptId"))
        if not key:
            continue
        text = _prompt_legend_label(item.get("promptText") or item.get("promptPreview"))
        if text and key not in prompt_text:
            prompt_text[key] = text
    legend = []
    for entry in entries[:PROMPT_LEGEND_LIMIT]:
        key = entry["promptKey"]
        prompt_key = _string_id(entry.get("promptId"))
        label = prompt_text.get(key) or prompt_text.get(prompt_key) or f"prompt {entry['promptId']}"
        token_index = entry.get("tokenIndex")
        token_text = _prompt_legend_label(entry.get("tokenText") or entry.get("token") or "")
        legend_entry = {
            **entry,
            "label": _prompt_legend_label(label),
        }
        if token_index is not None:
            legend_entry.update({
                "label": _prompt_legend_label(f"{label} / token {token_index}"),
                "tokenLabel": f"Token {token_index}",
                "tokenText": token_text,
            })
        legend.append(legend_entry)
    return legend, max(0, len(entries) - PROMPT_LEGEND_LIMIT)


def build_model_meta(summary: dict, local_model_context: dict | None, backend: str) -> dict:
    local_model_context = local_model_context or {}
    is_local = bool(local_model_context)
    metadata = local_model_context.get("metadata") or {}
    layer_count = (
        _int_or_none(local_model_context.get("trace_layer_count") or local_model_context.get("block_count"))
        if is_local
        else _int_or_none(summary.get("layers"))
    )
    hidden_size = (
        _int_or_none(local_model_context.get("embedding_length"))
        if is_local
        else _int_or_none(summary.get("d_model"))
    )
    heads = (
        _int_or_none(local_model_context.get("head_count"))
        if is_local
        else _int_or_none(summary.get("heads"))
    )
    context_length = (
        _int_or_none(local_model_context.get("context_length"))
        if is_local
        else _int_or_none(summary.get("context_length") or summary.get("n_ctx"))
    )
    meta = {
        "source": local_model_context.get("source") if is_local else "Local GGUF",
        "backend": backend,
        "modelName": local_model_context.get("display_name") if is_local else str(summary.get("model_name", "")),
        "modelPath": local_model_context.get("model_path") if is_local else str(summary.get("model_path", "")),
        "architecture": local_model_context.get("architecture") if is_local else str(summary.get("architecture", "local")),
        "layerCount": max(layer_count or 0, 0),
        "ggufLayerCount": _int_or_none(local_model_context.get("block_count")) if is_local else None,
        "ggufTraceLayerCount": _int_or_none(local_model_context.get("trace_layer_count")) if is_local else None,
        "nextnPredictLayers": _int_or_none(local_model_context.get("nextn_predict_layers")) if is_local else None,
        "hiddenSize": max(hidden_size or 0, 0),
        "attentionHeads": heads,
        "kvHeads": _int_or_none(local_model_context.get("head_count_kv")) if is_local else _int_or_none(summary.get("kv_heads")),
        "mlpIntermediateSize": _int_or_none(local_model_context.get("d_mlp")) if is_local else _int_or_none(summary.get("d_mlp")),
        "vocabSize": _int_or_none(metadata.get("tokenizer.ggml.tokens")) or _int_or_none(summary.get("vocab_size")),
        "contextLength": context_length,
        "quantization": str(metadata.get("general.file_type") or metadata.get("quantization") or ""),
        "parameterCount": _int_or_none(summary.get("parameters")),
        "tensorCount": _int_or_none(local_model_context.get("tensor_count")) if is_local else None,
        "metadataSource": "gguf" if is_local else "local",
        "metadataErrors": list(local_model_context.get("errors") or []),
        "visualizationMode": "unavailable",
    }
    meta["modelFingerprint"] = model_fingerprint(meta)
    return meta


def _batch_rows(artifact: dict) -> list[dict[str, Any]]:
    rows = []
    for index, prompt in enumerate(artifact.get("prompts", [])):
        prompt_id = prompt.get("prompt_id", index)
        rows.append({
            "batchId": str(prompt.get("batch_id") or f"batch-{prompt_id}"),
            "promptId": prompt_id,
            "label": prompt.get("label") or "unlabeled",
            "promptText": str(prompt.get("prompt") or ""),
            "promptPreview": _preview(prompt.get("prompt")),
            "tokenRange": "",
            "outputToken": _preview(prompt.get("output"), 32),
            "traceAvailable": any(
                isinstance(row, dict)
                and row.get("trace_available", True) is not False
                and _int_or_none(row.get("layer")) is not None
                for row in prompt.get("trace_rows", [])
            ),
        })
    return rows


def _artifact_trace_rows(artifact: dict) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    run_id = str(artifact.get("run_id") or "")
    for prompt_index, prompt in enumerate(artifact.get("prompts", [])):
        prompt_id = prompt.get("prompt_id", prompt_index)
        for row_index, row in enumerate(prompt.get("trace_rows", [])):
            if not isinstance(row, dict):
                continue
            merged = dict(row)
            if not merged.get("run_id"):
                merged["run_id"] = run_id
            merged.setdefault("prompt_id", prompt_id)
            merged.setdefault("prompt_index", row.get("prompt_index", prompt_index))
            if not merged.get("batch_id"):
                merged["batch_id"] = prompt.get("batch_id") or row.get("batch_id") or (f"batch-{prompt_id}" if prompt_id is not None else None)
            merged.setdefault("label", prompt.get("label") or "unlabeled")
            merged.setdefault("prompt_text", prompt.get("prompt") or "")
            merged.setdefault("_source_prompt_index", prompt_index)
            merged.setdefault("_source_row_index", row_index)
            rows.append(merged)
    return rows


def _available_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    available = []
    for row in rows:
        if row.get("trace_available", True) is False:
            continue
        if _int_or_none(row.get("layer")) is None:
            continue
        has_activation = row.get("activation_norm") is not None or row.get("norm") is not None or row.get("l2_norm") is not None
        if not has_activation and not row.get("top_dims") and not row.get("vector") and not row.get("nodes"):
            continue
        available.append(row)
    return available


def _fields_present(rows: list[dict[str, Any]]) -> list[str]:
    fields: set[str] = set()
    for row in rows:
        fields.update(key for key in row if not key.startswith("_"))
    return sorted(fields)


def _top_dims(row: dict[str, Any]) -> list[dict[str, Any]]:
    value = row.get("top_dims") or []
    return [item for item in value if isinstance(item, dict)]


# Per-build cache of converted trace vectors keyed by id(row). Cleared at the
# start of each payload build; trace rows live in session state so their ids
# are stable for the duration of a build.
_VECTOR_CACHE: dict[int, np.ndarray] = {}


def _raw_vector(row: dict[str, Any]) -> list[Any] | None:
    value = row.get("vector") or row.get("activation_vector")
    return value if isinstance(value, list) else None


def _has_vector(row: dict[str, Any]) -> bool:
    value = _raw_vector(row)
    return bool(value) and any(isinstance(item, (int, float)) for item in value)


def _vector(row: dict[str, Any]) -> np.ndarray:
    key = id(row)
    cached = _VECTOR_CACHE.get(key)
    if cached is not None:
        return cached
    value = _raw_vector(row)
    if not value:
        result = np.empty(0, dtype=np.float64)
    else:
        try:
            result = np.asarray(value, dtype=np.float64)
            if np.isnan(result).any():
                result = np.nan_to_num(result, nan=0.0, posinf=np.inf, neginf=-np.inf)
        except (TypeError, ValueError):
            result = np.asarray(
                [_float_or_zero(item) for item in value if isinstance(item, (int, float))],
                dtype=np.float64,
            )
    _VECTOR_CACHE[key] = result
    return result


def _hidden_size(rows: list[dict[str, Any]], model_meta: dict[str, Any]) -> int:
    hidden_size = _int_or_none(model_meta.get("hiddenSize")) or 0
    for row in rows:
        n_embd = _int_or_none(row.get("n_embd"))
        if n_embd:
            hidden_size = max(hidden_size, n_embd)
        vector = _raw_vector(row)
        if vector:
            hidden_size = max(hidden_size, len(vector))
        for item in _top_dims(row):
            dim = _int_or_none(item.get("dimension"))
            if dim is not None:
                hidden_size = max(hidden_size, dim + 1)
    return hidden_size


def _layer_count(rows: list[dict[str, Any]], model_meta: dict[str, Any]) -> int:
    count = _int_or_none(model_meta.get("layerCount")) or 0
    layer_values = [_int_or_none(row.get("layer")) for row in rows]
    layer_values = [layer for layer in layer_values if layer is not None]
    if layer_values:
        count = max(count, max(layer_values) + 1)
    return count


def _positive_count(value: Any) -> int | None:
    count = _int_or_none(value)
    return count if count is not None and count > 0 else None


def _layer_ids_from_rows(rows: list[dict[str, Any]]) -> list[int]:
    layer_ids = {
        layer
        for layer in (_int_or_none(row.get("layer")) for row in rows)
        if layer is not None and layer >= 0
    }
    return sorted(layer_ids)


def _layer_count_from_backend_info(info: dict[str, Any] | None) -> int | None:
    if not isinstance(info, dict):
        return None
    count = _positive_count(info.get("layers"))
    if count is not None:
        return count
    layers = info.get("layers")
    if isinstance(layers, list) and layers:
        return len(layers)
    meta = info.get("meta")
    if isinstance(meta, dict):
        count = _positive_count(meta.get("n_layer") or meta.get("n_layers"))
        if count is not None:
            return count
    return None


def _backend_info_from_sources(artifact: dict[str, Any], summary: dict[str, Any] | None, backend_info: dict[str, Any] | None) -> dict[str, Any] | None:
    if isinstance(backend_info, dict) and backend_info:
        return backend_info
    for source in (artifact, summary or {}, artifact.get("summary") if isinstance(artifact.get("summary"), dict) else {}):
        if not isinstance(source, dict):
            continue
        for key in ("backend_info", "backendInfo", "glass_info", "glassInfo"):
            value = source.get(key)
            if isinstance(value, dict) and value:
                return value
    return None


def _max_layer_from_mapping(value: dict[str, Any] | None) -> int | None:
    if not isinstance(value, dict):
        return None
    for key in ("max_layer", "maxLayer", "trace_max_layer", "traceMaxLayer"):
        layer = _int_or_none(value.get(key))
        if layer is not None and layer >= 0:
            return layer
    return None


def _trace_artifact_max_layer(artifact: dict[str, Any]) -> int | None:
    candidates = [
        artifact,
        artifact.get("summary") if isinstance(artifact.get("summary"), dict) else None,
        artifact.get("diagnostics") if isinstance(artifact.get("diagnostics"), dict) else None,
    ]
    for candidate in candidates:
        max_layer = _max_layer_from_mapping(candidate)
        if max_layer is not None:
            return max_layer
    for prompt in artifact.get("prompts", []):
        if not isinstance(prompt, dict):
            continue
        for key in ("trace_layers", "traceLayers"):
            values = prompt.get(key)
            if not isinstance(values, list):
                continue
            layer_values = [
                _int_or_none(item.get("layer") if isinstance(item, dict) else item)
                for item in values
            ]
            layer_values = [layer for layer in layer_values if layer is not None and layer >= 0]
            if layer_values:
                return max(layer_values)
    return None


def _contiguous_zero_based(layer_ids: list[int]) -> bool:
    return layer_ids == list(range(len(layer_ids)))


def _render_layer_warnings(
    layer_ids: list[int],
    *,
    backend_count: int | None,
    model_count: int | None,
    source: str,
) -> list[str]:
    warnings: list[str] = []
    if layer_ids and not _contiguous_zero_based(layer_ids):
        warnings.append(f"Trace layer ids are non-contiguous: {layer_ids}. Rendering actual layer ids only.")
    if source == "trace_rows" and layer_ids:
        trace_count = len(layer_ids)
        trace_last = max(layer_ids)
        if backend_count is not None and backend_count != trace_count:
            warnings.append(
                f"Layer count mismatch: trace layers {trace_count} (last L{trace_last}) but backend info reports {backend_count}."
            )
        if model_count is not None and model_count != trace_count:
            warnings.append(
                f"Layer count mismatch: trace layers {trace_count} (last L{trace_last}) but model metadata reports {model_count}."
            )
    return warnings


def resolve_render_layers(
    artifact: dict[str, Any],
    backend_info: dict[str, Any] | None,
    model_meta: dict[str, Any] | None,
) -> RenderLayerBounds:
    """Resolve visible renderer layers without inventing empty metadata tail layers."""

    model_meta = model_meta or {}
    summary = artifact.get("summary") if isinstance(artifact.get("summary"), dict) else {}
    backend_info = _backend_info_from_sources(artifact, summary, backend_info)
    backend_count = _layer_count_from_backend_info(backend_info)
    model_count = _positive_count(model_meta.get("layerCount"))

    trace_layer_ids = _layer_ids_from_rows(_available_rows(_artifact_trace_rows(artifact)))
    if trace_layer_ids:
        source = "trace_rows"
        layer_ids = trace_layer_ids
    else:
        max_layer = _trace_artifact_max_layer(artifact)
        if max_layer is not None:
            source = "trace_artifact_max_layer"
            layer_ids = list(range(max_layer + 1))
        elif backend_count is not None:
            source = "backend_info"
            layer_ids = list(range(backend_count))
        elif model_count is not None:
            source = "model_meta"
            layer_ids = list(range(model_count))
        else:
            source = "fallback"
            layer_ids = [0]

    layer_ids = sorted({layer for layer in layer_ids if layer >= 0}) or [0]
    return RenderLayerBounds(
        first_layer=layer_ids[0],
        last_layer=layer_ids[-1],
        layer_count=len(layer_ids),
        layer_ids=layer_ids,
        source=source,
        warnings=_render_layer_warnings(
            layer_ids,
            backend_count=backend_count,
            model_count=model_count,
            source=source,
        ),
    )


def model_identity_diagnostics(
    ui_selected_model_path: str | None,
    backend_info: dict[str, Any] | None,
    *,
    backend_process_model_path: str | None = None,
    active_model_fingerprint: str | None = None,
    ui_selected_model_name: str | None = None,
) -> dict[str, Any]:
    backend_info_path = _backend_model_path(backend_info)
    backend_info_name = _backend_model_name(backend_info)
    ui_selected_model_name = str(ui_selected_model_name or "").strip()
    mismatches: list[str] = []
    if ui_selected_model_path and backend_info_path and not _paths_match(ui_selected_model_path, backend_info_path):
        mismatches.append("UI selected model path differs from backend info model path")
    if ui_selected_model_path and backend_process_model_path and not _paths_match(ui_selected_model_path, backend_process_model_path):
        mismatches.append("UI selected model path differs from backend process model path")
    if backend_info_path and backend_process_model_path and not _paths_match(backend_info_path, backend_process_model_path):
        mismatches.append("backend info model path differs from backend process model path")
    if not backend_info_path and ui_selected_model_name and backend_info_name and ui_selected_model_name.lower() != "local" and ui_selected_model_name != backend_info_name:
        mismatches.append("UI selected model name differs from backend info model name")
    return {
        "uiSelectedModelPath": str(ui_selected_model_path or ""),
        "uiSelectedModelName": ui_selected_model_name,
        "backendInfoModelPath": backend_info_path,
        "backendProcessModelPath": str(backend_process_model_path or ""),
        "backendInfoModelName": backend_info_name,
        "activeModelFingerprint": active_model_fingerprint or "",
        "modelIdentityMismatch": bool(mismatches),
        "mismatchSummary": "; ".join(mismatches),
    }


def trace_layer_diagnostics(
    artifact: dict[str, Any],
    summary: dict[str, Any] | None = None,
    *,
    backend_info: dict[str, Any] | None = None,
    local_model_context: dict[str, Any] | None = None,
    ui_selected_model_path: str | None = None,
    ui_selected_model_name: str | None = None,
    backend_process_model_path: str | None = None,
    active_model_fingerprint: str | None = None,
) -> dict[str, Any]:
    summary = summary or artifact.get("summary") or {}
    backend = str(artifact.get("backend") or summary.get("backend") or "llama.cpp")
    model_meta = build_model_meta(summary, local_model_context, backend)
    resolved_backend_info = _backend_info_from_sources(artifact, summary, backend_info)
    render_bounds = resolve_render_layers(artifact, resolved_backend_info, model_meta)
    available = _available_rows(_artifact_trace_rows(artifact))
    requested_layer_ids = []
    if isinstance(artifact.get("summary"), dict):
        requested_layer_ids = _layer_ids_from_requested_summary(artifact.get("summary"))
    if not requested_layer_ids:
        requested_layer_ids = _layer_ids_from_requested_summary(summary)
    returned_layer_ids = _layer_ids_from_rows(available)
    backend_count = _layer_count_from_backend_info(resolved_backend_info)
    gguf_layer_count = _positive_count(model_meta.get("ggufLayerCount")) or _positive_count(model_meta.get("layerCount"))
    gguf_trace_layer_count = _positive_count(model_meta.get("ggufTraceLayerCount")) or _positive_count(model_meta.get("layerCount"))
    identity = model_identity_diagnostics(
        ui_selected_model_path,
        resolved_backend_info,
        backend_process_model_path=backend_process_model_path,
        active_model_fingerprint=active_model_fingerprint or str(model_meta.get("modelFingerprint") or ""),
        ui_selected_model_name=ui_selected_model_name,
    )

    warnings = list(render_bounds.warnings)
    if requested_layer_ids and returned_layer_ids and len(returned_layer_ids) < len(requested_layer_ids):
        warning = (
            "Trace returned fewer layers than requested: "
            f"requested {len(requested_layer_ids)} (last L{max(requested_layer_ids)}) "
            f"but returned {len(returned_layer_ids)} (last L{max(returned_layer_ids)})."
        )
        if warning not in warnings:
            warnings.append(warning)
    if identity["modelIdentityMismatch"]:
        warning = f"Model identity mismatch: {identity['mismatchSummary']}"
        if warning not in warnings:
            warnings.append(warning)

    stale_cache_suspected = bool(
        identity["modelIdentityMismatch"]
        or (requested_layer_ids and returned_layer_ids and len(returned_layer_ids) < len(requested_layer_ids))
        or (
            render_bounds.source == "trace_rows"
            and backend_count is not None
            and returned_layer_ids
            and len(returned_layer_ids) < backend_count
        )
    )

    diagnostics = {
        **identity,
        "ggufArchitecture": str(model_meta.get("architecture") or ""),
        "ggufLayerCount": gguf_layer_count,
        "ggufTraceLayerCount": gguf_trace_layer_count,
        "backendInfoLayerCount": backend_count,
        **_layer_range_fields("traceRequested", requested_layer_ids),
        **_layer_range_fields("traceReturned", returned_layer_ids),
        **_layer_range_fields("renderer", render_bounds.layer_ids),
        "renderLayerSource": render_bounds.source,
        "renderLayerCount": render_bounds.layer_count,
        "renderFirstLayer": render_bounds.first_layer,
        "renderLastLayer": render_bounds.last_layer,
        "renderLayerIds": render_bounds.layer_ids,
        "rendererLayerSource": render_bounds.source,
        "rendererLayerCount": render_bounds.layer_count,
        "rendererLayerIds": render_bounds.layer_ids,
        "staleCacheSuspected": stale_cache_suspected,
        "layerMismatchWarning": " | ".join(warnings),
    }
    return diagnostics


def managed_backend_process_model_path(server_bin: str | Path | None = None) -> str:
    try:
        from .llama_paths import DEFAULT_LLAMA_SERVER
    except Exception:
        DEFAULT_LLAMA_SERVER = Path("managed/llama.cpp-glass/build/bin/llama-server")

    target = _normalized_path(server_bin or DEFAULT_LLAMA_SERVER)
    if not target:
        return ""
    proc = Path("/proc")
    if not proc.exists():
        return ""
    for pid_dir in proc.iterdir():
        if not pid_dir.name.isdigit():
            continue
        try:
            cmdline = (pid_dir / "cmdline").read_bytes().split(b"\0")
        except Exception:
            continue
        args = [part.decode("utf-8", errors="replace") for part in cmdline if part]
        if not args:
            continue
        exe_path = ""
        try:
            exe_path = _normalized_path((pid_dir / "exe").resolve(strict=True))
        except Exception:
            exe_path = ""
        if _normalized_path(args[0]) != target and exe_path != target:
            continue
        for index, arg in enumerate(args):
            if arg in {"-m", "--model"} and index + 1 < len(args):
                return args[index + 1]
            if arg.startswith("--model="):
                return arg.split("=", 1)[1]
    return ""


def _unavailable_reason(rows: list[dict[str, Any]]) -> str:
    reasons: list[str] = []
    for row in rows:
        reason = str(row.get("unavailable_reason") or "").strip()
        if reason and reason not in reasons:
            reasons.append(reason)
    return " | ".join(reasons)


def _is_aggregated(row: dict[str, Any]) -> bool:
    if row.get("aggregation") or row.get("aggregated") is True:
        return True
    return row.get("prompt_id") is None


def _data_mode(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "unavailable"
    if all(_is_aggregated(row) for row in rows):
        return "aggregated"
    if any(_has_vector(row) for row in rows):
        return "real_vectors"
    if any(_top_dims(row) or row.get("nodes") for row in rows):
        return "top_dims_approx"
    return "scalar_layer_summary"


def _confidence_label(mode: str, confidence: float) -> str:
    if mode == "real_vectors" or confidence >= 0.85:
        return "high"
    if mode == "top_dims_approx":
        return "approximate"
    if confidence > 0:
        return "low"
    return "unavailable"


def _ordered_source_fields(fields: list[str]) -> list[str]:
    priority = ["vector", "top_dims", "nodes", "activation_norm", "member_count"]
    unique = []
    for field_name in [*priority, *fields]:
        if field_name in fields and field_name not in unique:
            unique.append(field_name)
    return unique


def _trace_sources(rows: list[dict[str, Any]]) -> list[str]:
    sources: list[str] = []
    for row in rows:
        source = str(row.get("trace_source") or "").strip()
        if source and source not in sources:
            sources.append(source)
    return sources


def _normalise_nodes(nodes: list[ActivationNode]) -> None:
    peak = max((node.activation for node in nodes), default=0.0)
    for node in nodes:
        node.normalized_activation = node.activation / peak if peak > 0 else 0.0


def _row_activation(row: dict[str, Any]) -> float:
    return _float_or_zero(row.get("activation_norm", row.get("norm", row.get("l2_norm"))))


def _node_y(cluster_id: int | str | None, hidden_size: int) -> float:
    if isinstance(cluster_id, int) and hidden_size > 1:
        return max(0.04, min(0.96, cluster_id / (hidden_size - 1)))
    return 0.5


def _node_from_dimension(
    row: dict[str, Any],
    *,
    dimension: int,
    activation: float,
    source_fields: list[str],
    confidence: float,
    mode: str,
    hidden_size: int,
    vector: list[float] | None = None,
) -> ActivationNode:
    layer = int(row["layer"])
    prompt_id = row.get("prompt_id")
    token_id = _int_or_none(row.get("token_index", row.get("token_id")))
    node_id = f"L{layer}-N{dimension}"
    return ActivationNode(
        run_id=str(row.get("run_id") or ""),
        batch_id=row.get("batch_id"),
        prompt_id=prompt_id,
        token_id=token_id,
        layer=layer,
        node_id=node_id,
        cluster_id=dimension,
        activation=abs(float(activation)),
        normalized_activation=0.0,
        node_range=[dimension, dimension],
        token_text=str(row.get("token") or ""),
        source_fields=source_fields,
        confidence=confidence,
        mode=mode,
        y=_node_y(dimension, hidden_size),
        prompt_label=str(row.get("label") or ""),
        prompt_text=str(row.get("prompt_text") or ""),
        prompt_preview_list=[_prompt_preview(row.get("prompt_text"))] if _prompt_preview(row.get("prompt_text")) else [],
        source_row_index=_int_or_none(row.get("_source_row_index")),
        vector=vector,
        real=mode == "real_vectors",
        trace_source=str(row.get("trace_source") or ""),
    )


def _row_nodes(row: dict[str, Any], data_mode: str, hidden_size: int, top_k: int) -> list[ActivationNode]:
    layer = _int_or_none(row.get("layer"))
    if layer is None:
        return []
    vector = _vector(row)
    if data_mode == "real_vectors" and vector.size:
        ranked = _top_abs_indices(vector, max(1, top_k))
        return [
            _node_from_dimension(
                row,
                dimension=dimension,
                activation=float(vector[dimension]),
                source_fields=["vector", "activation_norm"],
                confidence=0.90,
                mode="real_vectors",
                hidden_size=max(hidden_size, int(vector.size)),
                vector=vector,
            )
            for dimension in ranked
        ]
    dims = _top_dims(row)
    if dims:
        ranked_dims = sorted(
            dims,
            key=lambda item: abs(_float_or_zero(item.get("abs_activation", item.get("activation")))),
            reverse=True,
        )[: max(1, top_k)]
        nodes = []
        for item in ranked_dims:
            dimension = _int_or_none(item.get("dimension"))
            if dimension is None:
                continue
            nodes.append(_node_from_dimension(
                row,
                dimension=dimension,
                activation=_float_or_zero(item.get("abs_activation", item.get("activation"))),
                source_fields=["top_dims", "activation_norm"],
                confidence=0.48,
                mode="top_dims_approx",
                hidden_size=hidden_size,
            ))
        return nodes
    return []


def _aggregate_nodes(rows: list[dict[str, Any]], data_mode: str, hidden_size: int, top_k: int) -> list[ActivationNode]:
    buckets: dict[tuple[int, str], ActivationNode] = {}
    members: dict[tuple[int, str], set[str]] = {}
    prompts: dict[tuple[int, str], dict[str, str]] = {}
    observations: dict[tuple[int, str], list[ActivationNode]] = {}
    for row in rows:
        for node in _row_nodes(row, data_mode, hidden_size, top_k):
            key = (node.layer, node.node_id)
            if key not in buckets or node.activation > buckets[key].activation:
                buckets[key] = node
            members.setdefault(key, set()).add(f"{node.prompt_id}:{node.token_id}")
            if node.prompt_text:
                prompts.setdefault(key, {})[f"{node.batch_id}:{node.prompt_id}"] = node.prompt_text
            observations.setdefault(key, []).append(node)
    nodes = list(buckets.values())
    _normalise_nodes(nodes)
    observation_peak = max((node.activation for bucket in observations.values() for node in bucket), default=0.0)
    for node in nodes:
        key = (node.layer, node.node_id)
        observation_rows = sorted(observations.get(key, []), key=lambda item: item.activation, reverse=True)
        node.source_fields = _ordered_source_fields([*node.source_fields, "member_count"])
        node.prompt_label = f"{len(members.get(key, set()))} observations"
        node.prompt_preview_list = [_prompt_preview(text) for text in prompts.get(key, {}).values() if _prompt_preview(text)]
        if len(node.prompt_preview_list) == 1:
            node.prompt_text = node.prompt_preview_list[0]
        node.prompt_observations = [
            {
                "promptId": item.prompt_id,
                "batchId": item.batch_id,
                "tokenIndex": item.token_id,
                "tokenId": item.token_id,
                "token": item.token_text,
                "activationValue": item.activation,
                "activation": item.activation,
                "normalizedActivation": item.activation / observation_peak if observation_peak > 0 else 0.0,
                "promptText": item.prompt_text,
                "promptPreview": _prompt_preview(item.prompt_text),
                "layerId": f"L{item.layer}",
                "nodeId": item.node_id,
                "clusterId": item.cluster_id,
                "traceSource": item.trace_source,
                "dataMode": item.mode,
                "confidenceLabel": _confidence_label(item.mode, item.confidence),
            }
            for item in observation_rows
        ]
    return nodes


def _top_abs_indices(vector: np.ndarray, count: int) -> list[int]:
    magnitudes = np.abs(vector)
    if count < magnitudes.size:
        # Re-expand to every index tied with the k-th magnitude so ties break
        # by lowest dimension index, matching a stable descending sort.
        rough = np.argpartition(magnitudes, -count)[-count:]
        candidates = np.flatnonzero(magnitudes >= magnitudes[rough].min())
    else:
        candidates = np.arange(magnitudes.size)
    order = np.argsort(-magnitudes[candidates], kind="stable")
    return [int(index) for index in candidates[order][:count]]


def _vector_size(value: np.ndarray | list[float] | None) -> int:
    if value is None:
        return 0
    return int(value.size) if isinstance(value, np.ndarray) else len(value)


def _cosine(left: np.ndarray | list[float] | None, right: np.ndarray | list[float] | None) -> float:
    width = min(_vector_size(left), _vector_size(right))
    if width <= 0:
        return 0.0
    lv = np.asarray(left, dtype=np.float64)[:width]
    rv = np.asarray(right, dtype=np.float64)[:width]
    ln = float(np.linalg.norm(lv))
    rn = float(np.linalg.norm(rv))
    if ln <= 0 or rn <= 0:
        return 0.0
    return max(0.0, float(lv @ rv) / (ln * rn))


def _edge_between(left: ActivationNode, right: ActivationNode, data_mode: str) -> ActivationEdge:
    if data_mode == "real_vectors" and _vector_size(left.vector) and _vector_size(right.vector):
        method = "cosine_similarity"
        weight = _cosine(left.vector, right.vector)
        confidence = 0.88
    else:
        method = "nearest_projected_position"
        distance = abs(float(left.y) - float(right.y))
        weight = max(0.0, 1.0 - distance)
        confidence = 0.42
    return ActivationEdge(
        run_id=left.run_id,
        batch_id=left.batch_id,
        prompt_id=left.prompt_id,
        token_id=left.token_id,
        from_layer=left.layer,
        to_layer=right.layer,
        from_node_id=left.node_id,
        to_node_id=right.node_id,
        weight=weight,
        method=method,
        confidence=confidence,
        prompt_text=left.prompt_text,
    )


def _rows_by_identity(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        if _is_aggregated(row):
            continue
        token_id = _int_or_none(row.get("token_index", row.get("token_id")))
        key = (_string_id(row.get("batch_id")), _string_id(row.get("prompt_id")), _string_id(token_id))
        grouped.setdefault(key, []).append(row)
    return grouped


def _build_paths(
    rows: list[dict[str, Any]],
    data_mode: str,
    hidden_size: int,
    top_k: int,
    layer_ids: list[int] | None = None,
) -> list[ActivationPath]:
    if data_mode not in {"real_vectors", "top_dims_approx"}:
        return []
    layer_ordinals = {layer: index for index, layer in enumerate(layer_ids or [])}
    paths: list[ActivationPath] = []
    for (_batch_id, _prompt_id, _token_id), identity_rows in sorted(_rows_by_identity(rows).items(), key=lambda item: item[0]):
        rows_by_layer: dict[int, list[dict[str, Any]]] = {}
        for row in identity_rows:
            layer = _int_or_none(row.get("layer"))
            if layer is not None:
                rows_by_layer.setdefault(layer, []).append(row)
        nodes: list[ActivationNode] = []
        branches: list[ActivationNode] = []
        for layer in sorted(rows_by_layer):
            candidates: list[ActivationNode] = []
            for row in rows_by_layer[layer]:
                candidates.extend(_row_nodes(row, data_mode, hidden_size, top_k))
            if not candidates:
                continue
            candidates.sort(key=lambda node: node.activation, reverse=True)
            nodes.append(candidates[0])
            branches.extend(candidates[1:])
        if not nodes:
            continue
        _normalise_nodes(nodes)
        _normalise_nodes(branches)
        edges = []
        for left, right in zip(nodes, nodes[1:]):
            if layer_ordinals:
                adjacent = layer_ordinals.get(right.layer) == layer_ordinals.get(left.layer, -2) + 1
            else:
                adjacent = right.layer == left.layer + 1
            if adjacent:
                edges.append(_edge_between(left, right, data_mode))
        path_confidence = min((node.confidence for node in nodes), default=0.0)
        paths.append(ActivationPath(
            run_id=nodes[0].run_id,
            batch_id=nodes[0].batch_id,
            prompt_id=nodes[0].prompt_id,
            token_id=nodes[0].token_id,
            nodes=nodes,
            edges=edges,
            path_confidence=path_confidence,
            prompt_text=nodes[0].prompt_text,
            branches=branches,
        ))
    return paths


def _build_heatmap(rows: list[dict[str, Any]], hidden_size: int) -> list[dict[str, Any]]:
    heat: dict[tuple[int, int | str], dict[str, Any]] = {}
    for row in rows:
        layer = _int_or_none(row.get("layer"))
        if layer is None:
            continue
        dims = _top_dims(row)
        vector = _vector(row)
        if dims:
            items: list[tuple[int | str, float]] = [
                (_int_or_none(item.get("dimension")) or 0, abs(_float_or_zero(item.get("abs_activation", item.get("activation")))))
                for item in dims
            ]
        elif vector.size:
            ranked = _top_abs_indices(vector, DEFAULT_TOP_K)
            items = [(idx, abs(float(vector[idx]))) for idx in ranked]
        else:
            items = [("scalar", _row_activation(row))]
        for cluster_id, activation in items:
            key = (layer, cluster_id)
            cell = heat.setdefault(key, {
                "layer": layer,
                "clusterId": cluster_id,
                "nodeId": f"L{layer}-N{cluster_id}" if isinstance(cluster_id, int) else f"L{layer}-S0",
                "activationSum": 0.0,
                "activationMax": 0.0,
                "count": 0,
                "promptIds": set(),
                "promptTexts": {},
                "y": _node_y(cluster_id, hidden_size),
            })
            cell["activationSum"] += activation
            cell["activationMax"] = max(cell["activationMax"], activation)
            cell["count"] += 1
            if row.get("prompt_id") is not None:
                cell["promptIds"].add(row.get("prompt_id"))
            prompt_text = _prompt_preview(row.get("prompt_text"))
            if prompt_text:
                cell["promptTexts"][f"{row.get('batch_id')}:{row.get('prompt_id')}"] = prompt_text
    peak = max((cell["activationMax"] for cell in heat.values()), default=0.0)
    result = []
    for cell in sorted(heat.values(), key=lambda item: (item["layer"], str(item["clusterId"]))):
        prompt_previews = list(cell["promptTexts"].values())
        result.append({
            **{key: value for key, value in cell.items() if key not in {"promptIds", "promptTexts"}},
            "activationMean": cell["activationSum"] / cell["count"] if cell["count"] else 0.0,
            "normalizedActivation": cell["activationMax"] / peak if peak > 0 else 0.0,
            "promptCount": len(cell["promptIds"]),
            "promptIds": sorted(cell["promptIds"], key=lambda value: str(value)),
            "promptPreviewList": prompt_previews,
            "promptPreviewTop": prompt_previews[:5],
            "promptPreviewMoreCount": max(0, len(prompt_previews) - 5),
        })
    return result


def _prompt_count(artifact: dict, rows: list[dict[str, Any]]) -> int:
    summary_count = _int_or_none((artifact.get("summary") or {}).get("prompt_count"))
    prompt_ids = {row.get("prompt_id") for row in rows if row.get("prompt_id") is not None}
    if prompt_ids:
        return len(prompt_ids)
    return summary_count or len(artifact.get("prompts", []))


def _batch_count(rows: list[dict[str, Any]]) -> int:
    return len({row.get("batch_id") for row in rows if row.get("batch_id") is not None})


def _token_count(rows: list[dict[str, Any]]) -> int:
    return len({
        (row.get("prompt_id"), _int_or_none(row.get("token_index", row.get("token_id"))))
        for row in rows
        if row.get("prompt_id") is not None and _int_or_none(row.get("token_index", row.get("token_id"))) is not None
    })


def _rows_per_layer(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        layer = _int_or_none(row.get("layer"))
        if layer is not None:
            key = str(layer)
            counts[key] = counts.get(key, 0) + 1
    return counts


def _default_visualization_mode(data_mode: str, prompt_count: int, requested: str | None) -> str:
    if requested in VISUALIZATION_MODES:
        return requested
    if data_mode in {"aggregated", "scalar_layer_summary", "unavailable"}:
        return "aggregate_heatmap"
    if prompt_count <= 1:
        return "single_prompt"
    return "batch_overlay"


def _filter_rows_for_renderer(
    rows: list[dict[str, Any]],
    *,
    mode: str,
    selected_prompt: Any,
    selected_token: int | None,
) -> list[dict[str, Any]]:
    if mode in {"aggregate_heatmap", "compare_prompts"}:
        return rows
    filtered = rows
    if mode == "single_prompt" and selected_prompt is not None:
        filtered = [row for row in filtered if _string_id(row.get("prompt_id")) == _string_id(selected_prompt)]
    if selected_token is not None and mode in {"single_prompt", "batch_overlay"}:
        filtered = [
            row
            for row in filtered
            if _int_or_none(row.get("token_index", row.get("token_id"))) == selected_token
        ]
    return filtered


def _normalise_token_selection_mode(value: str | None, selected_token: int | None) -> str:
    if selected_token is not None:
        return "specific_token"
    if value == "first_context_token":
        return "first_context_token"
    if value == "all_prompt_tokens":
        return "all_prompt_tokens"
    return "final_prompt_token"


def _path_identity_key(path: ActivationPath) -> tuple[str, str, str]:
    return (_string_id(path.batch_id), _string_id(path.prompt_id), _string_id(path.token_id))


def _row_identity_key(row: dict[str, Any]) -> tuple[str, str, str]:
    token_id = _int_or_none(row.get("token_index", row.get("token_id")))
    return (_string_id(row.get("batch_id")), _string_id(row.get("prompt_id")), _string_id(token_id))


def _final_token_paths_by_prompt(paths: list[ActivationPath]) -> list[ActivationPath]:
    selected: dict[tuple[str, str], ActivationPath] = {}
    for path in paths:
        key = (_string_id(path.batch_id), _string_id(path.prompt_id))
        current = selected.get(key)
        if current is None:
            selected[key] = path
            continue
        current_token = current.token_id if current.token_id is not None else -1
        path_token = path.token_id if path.token_id is not None else -1
        if path_token > current_token:
            selected[key] = path
    return [selected[key] for key in sorted(selected)]


def _first_token_paths_by_prompt(paths: list[ActivationPath]) -> list[ActivationPath]:
    selected: dict[tuple[str, str], ActivationPath] = {}
    for path in paths:
        key = (_string_id(path.batch_id), _string_id(path.prompt_id))
        current = selected.get(key)
        if current is None:
            selected[key] = path
            continue
        current_token = current.token_id if current.token_id is not None else 10**12
        path_token = path.token_id if path.token_id is not None else 10**12
        if path_token < current_token:
            selected[key] = path
    return [selected[key] for key in sorted(selected)]


def _limit_token_paths(paths: list[ActivationPath], limit: int) -> tuple[list[ActivationPath], int, bool]:
    effective_limit = max(1, int(limit or ALL_PROMPT_TOKEN_PATH_LIMIT))
    uncapped_count = len(paths)
    if uncapped_count <= effective_limit:
        return paths, uncapped_count, False
    return paths[:effective_limit], uncapped_count, True


def _filter_rows_for_paths(rows: list[dict[str, Any]], paths: list[ActivationPath]) -> list[dict[str, Any]]:
    wanted = {_path_identity_key(path) for path in paths}
    return [row for row in rows if _row_identity_key(row) in wanted]


def _path_completeness_warnings(paths: list[ActivationPath], last_layer: int) -> list[str]:
    warnings: list[str] = []
    incomplete: list[str] = []
    for path in paths:
        path_last = max((node.layer for node in path.nodes), default=None)
        if path_last is not None and path_last < last_layer:
            incomplete.append(f"{path.batch_id}:{path.prompt_id}:{path.token_id} ends at L{path_last}")
    if incomplete:
        warnings.append(
            f"Selected path ends before last trace-supported layer L{last_layer}: {', '.join(incomplete[:5])}."
        )
    return warnings


def inspect_trace_artifact(artifact: dict, summary: dict | None = None, local_model_context: dict | None = None) -> dict[str, Any]:
    summary = summary or artifact.get("summary") or {}
    backend = str(artifact.get("backend") or summary.get("backend") or "llama.cpp")
    model_meta = build_model_meta(summary, local_model_context, backend)
    all_rows = _artifact_trace_rows(artifact)
    available = _available_rows(all_rows)
    render_bounds = resolve_render_layers(artifact, _backend_info_from_sources(artifact, summary, None), model_meta)
    trace_layer_ids = _layer_ids_from_rows(available)
    backend_count = _layer_count_from_backend_info(_backend_info_from_sources(artifact, summary, None))
    model_count = _positive_count(model_meta.get("layerCount"))
    data_mode = _data_mode(available)
    prompt_count = _prompt_count(artifact, available)
    batch_count = _batch_count(available)
    token_count = _token_count(available)
    renderer_mode = _default_visualization_mode(data_mode, prompt_count, None)
    layer_diagnostics = trace_layer_diagnostics(
        artifact,
        summary,
        local_model_context=local_model_context,
    )
    return {
        "run_id": artifact.get("run_id"),
        "model": artifact.get("model") or model_meta.get("modelName"),
        "batch_count": batch_count,
        "prompt_count": prompt_count,
        "token_count": token_count,
        "layer_count": render_bounds.layer_count,
        "rows": len(available),
        "rows_per_layer": _rows_per_layer(available),
        "fields_present": _fields_present(all_rows),
        "trace_source": ", ".join(_trace_sources(available)),
        "vectors_present": any(_has_vector(row) for row in available),
        "include_vectors_response": any(row.get("include_vectors_response") is True for row in available) or any(_has_vector(row) for row in available),
        "vector_availability": "available" if any(_has_vector(row) for row in available) else "unavailable",
        "node_availability": "available" if any(_top_dims(row) or _has_vector(row) or row.get("nodes") for row in available) else "unavailable",
        "token_ranges_present": any(row.get("token_range") or row.get("tokenRange") for row in available),
        "node_ranges_present": any(row.get("node_range") or row.get("nodeRange") for row in available),
        "top_dims_present": any(_top_dims(row) for row in available),
        "activation_magnitudes_present": any(row.get("activation_norm") is not None or row.get("norm") is not None or row.get("l2_norm") is not None for row in available),
        "path_edge_data_exists": any(row.get("edges") or row.get("paths") for row in available),
        "data_granularity": "aggregated" if data_mode == "aggregated" else "raw" if data_mode in {"real_vectors", "top_dims_approx", "scalar_layer_summary"} else "unavailable",
        "data_mode": data_mode,
        "renderer_mode": renderer_mode,
        "mode": renderer_mode,
        "renderLayerSource": render_bounds.source,
        "renderLayerCount": render_bounds.layer_count,
        "renderFirstLayer": render_bounds.first_layer,
        "renderLastLayer": render_bounds.last_layer,
        "renderLayerIds": render_bounds.layer_ids,
        "traceLayerCount": len(trace_layer_ids),
        "traceMinLayer": min(trace_layer_ids) if trace_layer_ids else None,
        "traceMaxLayer": max(trace_layer_ids) if trace_layer_ids else None,
        "backendInfoLayerCount": backend_count,
        "modelMetaLayerCount": model_count,
        "layerMismatchWarning": " | ".join(render_bounds.warnings),
        **layer_diagnostics,
    }


def build_activation_map(
    artifact: dict,
    summary: dict,
    local_model_context: dict | None = None,
    *,
    backend_info: dict[str, Any] | None = None,
    ui_selected_model_path: str | None = None,
    ui_selected_model_name: str | None = None,
    backend_process_model_path: str | None = None,
    active_model_fingerprint: str | None = None,
    visualization_mode: str | None = None,
    selected_prompt: Any = None,
    selected_token: int | None = None,
    token_selection_mode: str = "final_prompt_token",
    all_token_path_limit: int = ALL_PROMPT_TOKEN_PATH_LIMIT,
    compare_prompt: Any = None,
    top_k: int = DEFAULT_TOP_K,
) -> ActivationMap:
    _VECTOR_CACHE.clear()
    backend = str(artifact.get("backend") or summary.get("backend") or "llama.cpp")
    model_meta = build_model_meta(summary, local_model_context, backend)
    rows = _available_rows(_artifact_trace_rows(artifact))
    data_mode = _data_mode(rows)
    hidden_size = _hidden_size(rows, model_meta)
    if hidden_size > model_meta.get("hiddenSize", 0):
        model_meta["hiddenSize"] = hidden_size
    render_bounds = resolve_render_layers(artifact, backend_info, model_meta)
    trace_layer_ids = _layer_ids_from_rows(rows)
    resolved_backend_info = _backend_info_from_sources(artifact, summary, backend_info)
    model_meta_layer_count = _positive_count(model_meta.get("layerCount"))
    layer_count = render_bounds.layer_count
    prompt_count = _prompt_count(artifact, rows)
    batch_count = _batch_count(rows)
    mode = _default_visualization_mode(data_mode, prompt_count, visualization_mode)
    resolved_token_selection_mode = _normalise_token_selection_mode(token_selection_mode, selected_token)

    warnings: list[str] = []
    if data_mode == "aggregated":
        warnings.append("Backend trace is already aggregated. Per-prompt paths unavailable.")
        mode = "aggregate_heatmap" if mode != "compare_prompts" else mode
    elif data_mode == "scalar_layer_summary":
        warnings.append("Trace contains scalar layer rows without nodes or vectors. Per-prompt paths unavailable.")
        mode = "aggregate_heatmap" if mode in {"single_prompt", "batch_overlay"} else mode
    elif data_mode == "top_dims_approx":
        warnings.append("Real activation vectors were not returned by the backend. Showing top-k dimension approximation only.")
    elif data_mode == "unavailable":
        warnings.append(_unavailable_reason(rows) or "activation trace data is unavailable")
        mode = "aggregate_heatmap"

    paths = _build_paths(rows, data_mode, hidden_size, top_k, render_bounds.layer_ids)
    if selected_prompt is not None and mode == "single_prompt":
        paths = [path for path in paths if _string_id(path.prompt_id) == _string_id(selected_prompt)]
    if mode == "single_prompt" and paths:
        if selected_prompt is None:
            first_prompt = paths[0].prompt_id
            paths = [path for path in paths if _string_id(path.prompt_id) == _string_id(first_prompt)]
    if selected_token is not None and mode in {"single_prompt", "batch_overlay"}:
        paths = [path for path in paths if path.token_id == selected_token]
    elif mode in {"single_prompt", "batch_overlay"} and paths:
        if resolved_token_selection_mode == "final_prompt_token":
            paths = _final_token_paths_by_prompt(paths)
        elif resolved_token_selection_mode == "first_context_token":
            paths = _first_token_paths_by_prompt(paths)
    if mode in {"aggregate_heatmap", "compare_prompts"}:
        paths = []

    path_count_uncapped = len(paths)
    token_selection_capped = False
    token_selection_path_limit = None
    if mode in {"single_prompt", "batch_overlay"} and resolved_token_selection_mode == "all_prompt_tokens":
        paths, path_count_uncapped, token_selection_capped = _limit_token_paths(paths, all_token_path_limit)
        token_selection_path_limit = max(1, int(all_token_path_limit or ALL_PROMPT_TOKEN_PATH_LIMIT))
        if token_selection_capped:
            warnings.append(
                f"All prompt tokens capped at {token_selection_path_limit} rendered paths out of {path_count_uncapped}. "
                "Use a specific token or final/first token mode for full-detail inspection."
            )

    path_incomplete_warnings = _path_completeness_warnings(paths, render_bounds.last_layer)
    warnings.extend(path_incomplete_warnings)

    selected_prompt_id = selected_prompt if selected_prompt is not None else (paths[0].prompt_id if paths else None)
    selected_token_id = selected_token if resolved_token_selection_mode == "specific_token" else None
    selected_batch_id = paths[0].batch_id if paths else None
    if mode in {"single_prompt", "batch_overlay"} and resolved_token_selection_mode in {"final_prompt_token", "first_context_token", "all_prompt_tokens"}:
        renderer_rows = _filter_rows_for_paths(rows, paths)
    else:
        renderer_rows = _filter_rows_for_renderer(
            rows,
            mode=mode,
            selected_prompt=selected_prompt_id,
            selected_token=selected_token_id,
        )
    aggregate_nodes = _aggregate_nodes(renderer_rows, data_mode, hidden_size, top_k) if data_mode in {"real_vectors", "top_dims_approx"} else []
    heatmap_rows = rows if mode == "aggregate_heatmap" else renderer_rows
    heatmap = _build_heatmap(heatmap_rows, hidden_size)

    diagnostics = inspect_trace_artifact(artifact, summary, local_model_context)
    diagnostics.update(trace_layer_diagnostics(
        artifact,
        summary,
        backend_info=resolved_backend_info,
        local_model_context=local_model_context,
        ui_selected_model_path=ui_selected_model_path,
        ui_selected_model_name=ui_selected_model_name,
        backend_process_model_path=backend_process_model_path,
        active_model_fingerprint=active_model_fingerprint,
    ))
    diagnostic_warnings = [*warnings, *[warning for warning in render_bounds.warnings if warning not in warnings]]
    layer_mismatch_warning = str(diagnostics.get("layerMismatchWarning") or "").strip()
    if layer_mismatch_warning and layer_mismatch_warning not in diagnostic_warnings:
        diagnostic_warnings.append(layer_mismatch_warning)
    diagnostics.update({
        "warnings": diagnostic_warnings,
        "dataMode": data_mode,
        "renderer_mode": mode,
        "rendererMode": mode,
        "visualizationMode": mode,
        "unavailableReason": _unavailable_reason(rows),
        "edgeCount": sum(len(path.edges) for path in paths),
        "nodeCount": len(aggregate_nodes),
        "pathCount": len(paths),
        "topK": top_k,
        "selectedPromptId": selected_prompt_id,
        "selectedTokenId": selected_token_id,
        "tokenSelectionMode": resolved_token_selection_mode,
        "tokenSelectionPathLimit": token_selection_path_limit,
        "tokenSelectionPathCountUncapped": path_count_uncapped,
        "tokenSelectionPathCountRendered": len(paths),
        "tokenSelectionCapped": token_selection_capped,
        "comparePromptId": compare_prompt,
        "modelMeta": model_meta,
        "renderLayerSource": render_bounds.source,
        "renderLayerCount": render_bounds.layer_count,
        "rendererLayerCount": render_bounds.layer_count,
        "renderFirstLayer": render_bounds.first_layer,
        "renderLastLayer": render_bounds.last_layer,
        "rendererMinLayer": render_bounds.first_layer,
        "rendererMaxLayer": render_bounds.last_layer,
        "renderLayerIds": render_bounds.layer_ids,
        "rendererLayerIds": render_bounds.layer_ids,
        "traceLayerCount": len(trace_layer_ids),
        "traceMinLayer": min(trace_layer_ids) if trace_layer_ids else None,
        "traceMaxLayer": max(trace_layer_ids) if trace_layer_ids else None,
        "traceReturnedLayerCount": len(trace_layer_ids),
        "traceReturnedMinLayer": min(trace_layer_ids) if trace_layer_ids else None,
        "traceReturnedMaxLayer": max(trace_layer_ids) if trace_layer_ids else None,
        "backendInfoLayerCount": _layer_count_from_backend_info(resolved_backend_info),
        "modelMetaLayerCount": model_meta_layer_count,
        "layerMismatchWarning": diagnostics.get("layerMismatchWarning") or " | ".join(render_bounds.warnings),
        "pathCompletenessWarning": " | ".join(path_incomplete_warnings),
    })

    return ActivationMap(
        mode=mode,
        run_id=str(artifact.get("run_id") or ""),
        model=str(artifact.get("model") or model_meta.get("modelName") or ""),
        layer_count=layer_count,
        prompt_count=prompt_count,
        batch_count=batch_count,
        selected_prompt_id=selected_prompt_id,
        selected_batch_id=selected_batch_id,
        selected_token_id=selected_token_id,
        token_selection_mode=resolved_token_selection_mode,
        paths=paths,
        heatmap=heatmap,
        diagnostics=diagnostics,
        nodes=aggregate_nodes,
        render_bounds=render_bounds,
    )


def _layer_rows(render_bounds: RenderLayerBounds, nodes: list[ActivationNode], data_mode: str) -> list[dict[str, Any]]:
    by_layer: dict[int, list[ActivationNode]] = {}
    for node in nodes:
        by_layer.setdefault(node.layer, []).append(node)
    layer_ordinals = {layer: idx for idx, layer in enumerate(render_bounds.layer_ids)}
    rows = []
    for ordinal, layer_index in enumerate(render_bounds.layer_ids):
        layer_nodes = by_layer.get(layer_index, [])
        active = [node for node in layer_nodes if node.activation > 0]
        rows.append({
            "layerId": f"L{layer_index}",
            "index": layer_index,
            "ordinal": ordinal,
            "renderIndex": ordinal,
            "x": _layer_x(layer_index, layer_ordinals, render_bounds.layer_count),
            "name": f"L{layer_index}",
            "layerType": "llm_block",
            "nodeCount": len(layer_nodes),
            "groupCount": len(layer_nodes),
            "activationDensity": (len(active) / len(layer_nodes)) if layer_nodes else 0.0,
            "topActiveGroups": [node.node_id for node in sorted(active, key=lambda node: node.activation, reverse=True)[:3]],
            "visualizationMode": data_mode if layer_nodes else "unavailable",
            "selected": layer_index == 0,
        })
    return rows


def _node_group_rows(nodes: list[ActivationNode], prompt_styles: dict[str, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    prompt_styles = prompt_styles or {}
    rows = []
    for node in nodes:
        observations = node.prompt_observations or [{
            "promptId": node.prompt_id,
            "batchId": node.batch_id,
            "tokenIndex": node.token_id,
            "tokenId": node.token_id,
            "token": node.token_text,
            "activationValue": node.activation,
            "activation": node.activation,
            "normalizedActivation": node.normalized_activation,
            "promptText": node.prompt_text,
            "promptPreview": _prompt_preview(node.prompt_text),
            "layerId": f"L{node.layer}",
            "nodeId": node.node_id,
            "clusterId": node.cluster_id,
        }]
        styled_observations = [
            {
                **item,
                **_style_for_trace_item(prompt_styles, item),
            }
            for item in observations
        ]
        prompt_ids = sorted(
            {item.get("promptId") for item in styled_observations if item.get("promptId") is not None},
            key=_prompt_sort_key,
        )
        batch_ids = sorted({str(item.get("batchId")) for item in styled_observations if item.get("batchId")})
        token_ids = sorted(
            {item.get("tokenIndex") for item in styled_observations if item.get("tokenIndex") is not None},
            key=lambda value: int(value) if str(value).lstrip("-").isdigit() else str(value),
        )
        prompt_previews = []
        for item in styled_observations:
            preview = _prompt_preview(item.get("promptText") or item.get("promptPreview"))
            if preview and preview not in prompt_previews:
                prompt_previews.append(preview)
        prompt_overlap_count = len(prompt_ids)
        color_strategy = "multi_prompt_overlap" if prompt_overlap_count > 1 else "prompt_color"
        rows.append({
            "groupId": node.node_id,
            "nodeId": node.node_id,
            "layerId": f"L{node.layer}",
            "layer": node.layer,
            "name": str(node.cluster_id),
            "label": str(node.cluster_id),
            "clusterId": node.cluster_id,
            "tokenRange": [node.token_id, node.token_id] if node.token_id is not None else None,
            "nodeRange": node.node_range,
            "sourceIndices": list(range(node.node_range[0], node.node_range[1] + 1)) if node.node_range else [],
            "groupingMethod": "vector_dominant_dimension" if node.mode == "real_vectors" else "top_dim_bucket",
            "activationValue": node.activation,
            "activation": node.activation,
            "normalizedActivation": node.normalized_activation,
            "attributionScore": node.normalized_activation,
            "batchParticipation": len(batch_ids) or 1,
            "observationCount": len(styled_observations),
            "promptCount": prompt_overlap_count,
            "promptOverlapCount": prompt_overlap_count,
            "promptIds": prompt_ids,
            "batchIds": batch_ids,
            "tokenIds": token_ids,
            "promptActivations": styled_observations,
            "promptColorStrategy": color_strategy,
            "box2Radius": 2.8 + sqrt(max(0.0, min(1.0, node.normalized_activation))) * 7.4,
            "box2Opacity": 0.16 + max(0.0, min(1.0, node.normalized_activation)) * 0.72,
            "confidence": node.confidence,
            "confidenceLabel": _confidence_label(node.mode, node.confidence),
            "sourceFields": node.source_fields,
            "traceSource": node.trace_source,
            "dataMode": node.mode,
            "approximationReason": "" if node.real else "top-k dimension node approximates a cluster because full vectors were unavailable",
            "visualizationMode": node.mode,
            "yPosition": node.y,
            "promptId": node.prompt_id,
            "batchId": node.batch_id,
            "tokenIndex": node.token_id,
            "token": node.token_text,
            "promptText": node.prompt_text,
            "promptPreview": _prompt_preview(node.prompt_text),
            "promptPreviewList": prompt_previews,
            "promptPreviewTop": prompt_previews[:5],
            "promptPreviewMoreCount": max(0, len(prompt_previews) - 5),
            "real": node.real,
            **_style_for_node(prompt_styles, node),
        })
    return rows


def _activation_sort_value(group: dict[str, Any]) -> float:
    value = group.get("activationValue", group.get("activation"))
    return _float_or_zero(value)


def _node_id_sort_key(value: Any) -> tuple[int, int | str]:
    text = _string_id(value)
    if "-N" in text:
        suffix = text.rsplit("-N", 1)[-1]
        if suffix.lstrip("-").isdigit():
            return (0, int(suffix))
    if text.lstrip("-").isdigit():
        return (0, int(text))
    return (1, text)


def _group_cluster_sort_key(group: dict[str, Any]) -> tuple[tuple[int, int | str], tuple[int, int | str]]:
    cluster = group.get("clusterId")
    return (_node_id_sort_key(cluster), _node_id_sort_key(group.get("nodeId") or group.get("groupId")))


def _node_range_start(group: dict[str, Any]) -> int | None:
    node_range = group.get("nodeRange") or group.get("node_range")
    if isinstance(node_range, list) and node_range:
        return _int_or_none(node_range[0])
    if isinstance(node_range, tuple) and node_range:
        return _int_or_none(node_range[0])
    return None


def _has_annotation(group: dict[str, Any]) -> bool:
    tags = group.get("annotationTags")
    note = str(group.get("annotationNote") or "").strip()
    return bool((isinstance(tags, list) and tags) or note)


def order_box2_groups(
    node_groups: list[dict[str, Any]],
    layer_id: str | None,
    mode: str = "position_order",
) -> list[dict[str, Any]]:
    """Return Box 2 groups in the requested visual order without mutating payload order."""

    selected_mode = mode if mode in BOX2_ARRANGEMENT_MODES else "position_order"
    groups = [
        group
        for group in list(node_groups or [])
        if layer_id is None or group.get("layerId") == layer_id
    ]

    def stable_key(group: dict[str, Any]) -> tuple[tuple[int, int | str], str]:
        return (_node_id_sort_key(group.get("nodeId") or group.get("groupId")), _string_id(group.get("groupId")))

    if selected_mode == "activation_desc":
        return sorted(groups, key=lambda group: (-_activation_sort_value(group), *stable_key(group)))
    if selected_mode == "activation_asc":
        return sorted(groups, key=lambda group: (_activation_sort_value(group), *stable_key(group)))
    if selected_mode == "cluster_id":
        return sorted(groups, key=lambda group: (*_group_cluster_sort_key(group), *stable_key(group)))
    if selected_mode == "node_range":
        return sorted(
            groups,
            key=lambda group: (
                _node_range_start(group) is None,
                _node_range_start(group) if _node_range_start(group) is not None else 0,
                *stable_key(group),
            ),
        )
    if selected_mode == "annotated_first":
        return sorted(groups, key=lambda group: (not _has_annotation(group), -_activation_sort_value(group), *stable_key(group)))
    return sorted(
        groups,
        key=lambda group: (
            _float_or_zero(group.get("yPosition", group.get("y", 0.5))),
            *stable_key(group),
        ),
    )


def build_box2_ordering(node_groups: list[dict[str, Any]]) -> dict[str, Any]:
    layer_ids = sorted(
        {str(group.get("layerId")) for group in node_groups if group.get("layerId")},
        key=lambda value: _node_id_sort_key(value.replace("L", "")),
    )
    return {
        "defaultMode": "position_order",
        "modes": [
            {"id": mode, "label": BOX2_ARRANGEMENT_LABELS[mode]}
            for mode in BOX2_ARRANGEMENT_MODES
        ],
        "ordersByLayer": {
            layer_id: {
                mode: [group.get("groupId") for group in order_box2_groups(node_groups, layer_id, mode)]
                for mode in BOX2_ARRANGEMENT_MODES
            }
            for layer_id in layer_ids
        },
    }


def _batch_lookup(map_data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(batch.get("batchId")): batch
        for batch in map_data.get("batches", [])
        if isinstance(batch, dict) and batch.get("batchId") is not None
    }


def _entry_token_id(entry: dict[str, Any]) -> int | None:
    return _int_or_none(entry.get("tokenIndex", entry.get("tokenId", entry.get("token_id"))))


def _matching_path(
    map_data: dict[str, Any],
    *,
    group_id: Any,
    prompt_id: Any,
    batch_id: Any,
    token_id: int | None,
) -> dict[str, Any] | None:
    for path in map_data.get("activationPaths", []):
        if not isinstance(path, dict):
            continue
        if prompt_id is not None and _string_id(path.get("promptId")) != _string_id(prompt_id):
            continue
        if batch_id is not None and _string_id(path.get("batchId")) != _string_id(batch_id):
            continue
        if token_id is not None and _int_or_none(path.get("tokenIndex", path.get("tokenId"))) != token_id:
            continue
        points = path.get("points") if isinstance(path.get("points"), list) else []
        if group_id and not any(_string_id(point.get("groupId") or point.get("nodeId")) == _string_id(group_id) for point in points if isinstance(point, dict)):
            continue
        return path
    return None


def get_prompt_hits_for_node(map_data: dict[str, Any], selected_node: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(selected_node, dict):
        return []
    diagnostics = map_data.get("diagnostics") if isinstance(map_data.get("diagnostics"), dict) else {}
    run_id = diagnostics.get("runId") or map_data.get("runId") or ""
    group_id = selected_node.get("groupId") or selected_node.get("nodeId")
    node_id = selected_node.get("nodeId") or selected_node.get("groupId")
    entries = selected_node.get("promptActivations") if isinstance(selected_node.get("promptActivations"), list) else []
    if not entries:
        has_identity = any(
            selected_node.get(key) is not None
            for key in ("promptId", "batchId", "tokenIndex", "tokenId", "promptText", "promptPreview")
        )
        entries = [selected_node] if has_identity else []
    batches = _batch_lookup(map_data)
    hits: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        prompt_id = entry.get("promptId", entry.get("prompt_id"))
        batch_id = entry.get("batchId", entry.get("batch_id"))
        token_id = _entry_token_id(entry)
        prompt_text = str(entry.get("promptText") or entry.get("prompt_text") or selected_node.get("promptText") or "")
        if prompt_id is None and batch_id is None and token_id is None and not prompt_text:
            continue
        path = _matching_path(map_data, group_id=group_id, prompt_id=prompt_id, batch_id=batch_id, token_id=token_id)
        batch = batches.get(str(batch_id)) if batch_id is not None else None
        activation = _float_or_zero(entry.get("activationValue", entry.get("activation", selected_node.get("activationValue", 0.0))))
        normalized = _float_or_zero(entry.get("normalizedActivation", selected_node.get("normalizedActivation", 0.0)))
        prompt_excerpt = _prompt_preview(entry.get("promptPreview") or prompt_text)
        hits.append({
            "run_id": run_id,
            "prompt_id": prompt_id,
            "batch_id": batch_id,
            "token_id": token_id,
            "token_text": str(entry.get("tokenText") or entry.get("token") or selected_node.get("token") or ""),
            "prompt_text": prompt_text,
            "prompt_excerpt": prompt_excerpt,
            "output_token": str((path or {}).get("outputToken") or (batch or {}).get("outputToken") or ""),
            "activation": activation,
            "normalized_activation": normalized,
            "layer": entry.get("layerId") or selected_node.get("layerId"),
            "cluster_id": entry.get("clusterId", selected_node.get("clusterId")),
            "node_id": entry.get("nodeId") or node_id,
            "node_range": selected_node.get("nodeRange"),
            "path_id": (path or {}).get("pathId"),
        })
    return sorted(
        hits,
        key=lambda hit: (
            -_float_or_zero(hit.get("activation")),
            _prompt_sort_key(hit.get("prompt_id")),
            _entry_token_id({"tokenIndex": hit.get("token_id")}) if hit.get("token_id") is not None else -1,
        ),
    )


def _activation_percentile(layer_groups: list[dict[str, Any]], activation: float) -> float | None:
    values = sorted(_activation_sort_value(group) for group in layer_groups)
    if not values:
        return None
    below_or_equal = sum(1 for value in values if value <= activation)
    return round((below_or_equal / len(values)) * 100.0, 2)


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    midpoint = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[midpoint]
    return (ordered[midpoint - 1] + ordered[midpoint]) / 2


def build_selected_node_details(map_data: dict[str, Any], selected_node: dict[str, Any] | None = None) -> dict[str, Any]:
    diagnostics = map_data.get("diagnostics") if isinstance(map_data.get("diagnostics"), dict) else {}
    model_meta = map_data.get("modelMeta") if isinstance(map_data.get("modelMeta"), dict) else {}
    selected = selected_node if isinstance(selected_node, dict) else diagnostics.get("selectedGroup")
    if not isinstance(selected, dict):
        selected = {}
    layer_id = selected.get("layerId") or (diagnostics.get("selectedLayer") or {}).get("layerId")
    node_groups = [group for group in map_data.get("nodeGroups", []) if isinstance(group, dict)]
    layer_groups = [group for group in node_groups if group.get("layerId") == layer_id]
    ordered_by_activation = order_box2_groups(layer_groups, layer_id, "activation_desc")
    group_id = selected.get("groupId")
    rank = next((index + 1 for index, group in enumerate(ordered_by_activation) if group.get("groupId") == group_id), None)
    activation = _activation_sort_value(selected)
    hits = get_prompt_hits_for_node(map_data, selected)
    hit_activations = [_float_or_zero(hit.get("activation")) for hit in hits]
    summary_values = hit_activations or ([activation] if selected else [])
    data_mode = map_data.get("dataMode") or diagnostics.get("dataMode") or diagnostics.get("data_mode")
    data_granularity = diagnostics.get("data_granularity")
    is_aggregated = data_mode == "aggregated" or data_granularity == "aggregated"
    unavailable_reason = ""
    if not hits:
        if is_aggregated:
            unavailable_reason = PROMPT_LEVEL_HITS_AGGREGATED_REASON
        elif not selected:
            unavailable_reason = "Prompt-level hits unavailable because no node or cluster is selected."
        else:
            unavailable_reason = "Prompt-level hits unavailable for this node."
    annotation_tags = selected.get("annotationTags") if isinstance(selected.get("annotationTags"), list) else []
    annotation_note = str(selected.get("annotationNote") or "")
    annotation_match = selected.get("annotationMatchType") or "none"
    confidence = selected.get("confidence", diagnostics.get("confidence"))
    data_mode = selected.get("dataMode") or selected.get("visualizationMode") or data_mode
    trace_source = selected.get("traceSource") or diagnostics.get("traceSource") or diagnostics.get("trace_source") or ""
    confidence_label = selected.get("confidenceLabel") or _confidence_label(str(data_mode or ""), _float_or_zero(confidence))
    return {
        "selected": {
            "model": model_meta.get("modelName") or diagnostics.get("model") or "",
            "backend": model_meta.get("backend") or diagnostics.get("backend") or "",
            "run_id": diagnostics.get("runId") or "",
            "layer": layer_id,
            "cluster_id": selected.get("clusterId"),
            "node_id": selected.get("nodeId") or selected.get("groupId"),
            "node_range": selected.get("nodeRange"),
            "group_label": selected.get("label") or selected.get("name") or "",
            "match": annotation_match,
            "confidence": confidence,
            "confidence_label": confidence_label,
            "data_mode": data_mode,
            "trace_source": trace_source,
            "visualization_mode": selected.get("visualizationMode") or diagnostics.get("visualizationMode") or map_data.get("visualizationMode") or "",
            "annotation_tags": annotation_tags,
            "annotation_note": annotation_note,
        },
        "activationSummary": {
            "activation": activation if selected else None,
            "normalized_activation": _float_or_zero(selected.get("normalizedActivation")) if selected else None,
            "activation_rank_within_selected_layer": rank,
            "activation_percentile": _activation_percentile(layer_groups, activation) if selected else None,
            "prompt_hit_count": len(hits),
            "max_activation": max(summary_values) if summary_values else None,
            "mean_activation": (sum(summary_values) / len(summary_values)) if summary_values else None,
            "median_activation": _median(summary_values),
        },
        "promptLevelHitsAvailable": bool(hits),
        "promptHitsUnavailableReason": unavailable_reason,
        "promptHits": hits,
        "annotation": {
            "tags": annotation_tags,
            "note": annotation_note,
            "match_type": annotation_match,
        },
    }


def _box2_diagnostics(
    selected_layer_row: dict[str, Any] | None,
    node_groups: list[dict[str, Any]],
    *,
    mode: str,
    prompt_color_mode: str,
) -> dict[str, Any]:
    selected_layer_id = (selected_layer_row or {}).get("layerId")
    visible_groups = [group for group in node_groups if group.get("layerId") == selected_layer_id] if selected_layer_id else []
    has_normalized = any(
        group.get("normalizedActivation") is not None and pd.notna(group.get("normalizedActivation"))
        for group in visible_groups
    )
    has_raw = any(
        group.get("activationValue") is not None and pd.notna(group.get("activationValue"))
        for group in visible_groups
    )
    if has_normalized:
        scaling = "normalized"
    elif has_raw:
        scaling = "layer_normalized"
    else:
        scaling = "unavailable"
    return {
        "selectedLayer": selected_layer_id,
        "visibleNodeCount": len(visible_groups),
        "activeNodeCount": sum(1 for group in visible_groups if float(group.get("activationValue") or 0.0) > 0.0),
        "activationScaling": scaling,
        "promptColorMode": prompt_color_mode,
        "overlappingPromptNodes": sum(1 for group in visible_groups if int(group.get("promptOverlapCount") or 0) > 1),
        "aggregateMode": mode == "aggregate_heatmap",
    }


def _empty_annotation_fields() -> dict[str, Any]:
    return {
        "annotationIds": [],
        "annotationMatchType": "none",
        "annotationMatchConfidence": "none",
        "annotationTags": [],
        "annotationNote": "",
    }


def _apply_annotation_matches(
    model_meta: dict[str, Any],
    node_groups: list[dict[str, Any]],
    heatmap: list[dict[str, Any]],
    annotations: dict[str, Any],
) -> None:
    for group in node_groups:
        match = get_annotations_for_node(
            model_meta,
            int(group.get("layer") or 0),
            group.get("clusterId"),
            group.get("nodeId") or group.get("groupId"),
            group.get("nodeRange"),
            annotations=annotations,
        )
        group.update(compact_annotation_match(match) if match.get("annotations") else _empty_annotation_fields())
    for cell in heatmap:
        match = get_annotations_for_node(
            model_meta,
            int(cell.get("layer") or 0),
            cell.get("clusterId"),
            cell.get("nodeId"),
            cell.get("nodeRange"),
            annotations=annotations,
        )
        cell.update(compact_annotation_match(match) if match.get("annotations") else _empty_annotation_fields())


def _edge_rows(paths: list[ActivationPath], prompt_styles: dict[str, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    prompt_styles = prompt_styles or {}
    rows: list[dict[str, Any]] = []
    for path in paths:
        for edge in path.edges:
            rows.append({
                "edgeId": f"{path.prompt_id}:{path.token_id}:{edge.from_node_id}->{edge.to_node_id}",
                "fromLayer": edge.from_layer,
                "fromLayerId": f"L{edge.from_layer}",
                "fromNodeId": edge.from_node_id,
                "fromGroupId": edge.from_node_id,
                "toLayer": edge.to_layer,
                "toLayerId": f"L{edge.to_layer}",
                "toNodeId": edge.to_node_id,
                "toGroupId": edge.to_node_id,
                "promptId": edge.prompt_id,
                "batchId": edge.batch_id,
                "tokenId": edge.token_id,
                "tokenIndex": edge.token_id,
                "promptText": edge.prompt_text,
                "promptPreview": _prompt_preview(edge.prompt_text),
                "promptPreviewList": [_prompt_preview(edge.prompt_text)] if _prompt_preview(edge.prompt_text) else [],
                "weight": edge.weight,
                "confidence": edge.confidence,
                "method": edge.method,
                "approximationReason": "" if edge.method == "cosine_similarity" else "edge is approximated from nearest projected node position; prompt/token identity is preserved",
                "visualizationMode": edge.method,
                **_style_for_edge(prompt_styles, edge),
            })
    return rows


def _layer_x(layer: int, layer_ordinals: dict[int, int], layer_count: int) -> float:
    ordinal = layer_ordinals.get(layer)
    if ordinal is None:
        ordinal = min(max(layer, 0), max(layer_count - 1, 0))
    if layer_count <= 1:
        return 0.5
    return ordinal / (layer_count - 1)


def _nearest_render_layer(target: int | None, layer_ids: list[int]) -> int | None:
    if not layer_ids:
        return None
    if target is None:
        return layer_ids[0]
    return min(layer_ids, key=lambda layer: (abs(layer - target), layer))


def _serializable_path_node(node: ActivationNode) -> dict[str, Any]:
    data = asdict(node)
    data.pop("vector", None)
    data.pop("prompt_observations", None)
    return data


def _path_rows(
    paths: list[ActivationPath],
    render_bounds: RenderLayerBounds,
    prompt_styles: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    prompt_styles = prompt_styles or {}
    path_rows = []
    layer_ordinals = {layer: index for index, layer in enumerate(render_bounds.layer_ids)}
    for path in paths:
        path_style = _style_for_path(prompt_styles, path)
        points = [
            {
                "layerId": f"L{node.layer}",
                "layerIndex": node.layer,
                "groupId": node.node_id,
                "nodeId": node.node_id,
                "groupIndex": node.cluster_id if isinstance(node.cluster_id, int) else 0,
                "x": _layer_x(node.layer, layer_ordinals, render_bounds.layer_count),
                "y": node.y,
                "activationValue": node.activation,
                "normalizedActivation": node.normalized_activation,
                "visualizationMode": node.mode,
                "promptId": node.prompt_id,
                "batchId": node.batch_id,
                "promptText": node.prompt_text,
                "promptPreview": _prompt_preview(node.prompt_text),
                "token": node.token_text,
                "tokenText": node.token_text,
                "tokenIndex": node.token_id,
                "tokenId": node.token_id,
                "clusterId": node.cluster_id,
                "nodeRange": node.node_range,
                "sourceFields": node.source_fields,
                "confidence": node.confidence,
                "real": node.real,
                **_style_for_node(prompt_styles, node),
            }
            for node in path.nodes
        ]
        branches = [
            {
                "layerId": f"L{node.layer}",
                "layerIndex": node.layer,
                "groupId": node.node_id,
                "nodeId": node.node_id,
                "x": _layer_x(node.layer, layer_ordinals, render_bounds.layer_count),
                "y": node.y,
                "activationValue": node.activation,
                "normalizedActivation": node.normalized_activation,
                "promptId": node.prompt_id,
                "batchId": node.batch_id,
                "promptText": node.prompt_text,
                "promptPreview": _prompt_preview(node.prompt_text),
                "tokenIndex": node.token_id,
                "token": node.token_text,
                "confidence": node.confidence,
                **_style_for_node(prompt_styles, node),
            }
            for node in path.branches
        ]
        path_rows.append({
            "pathId": f"{path.batch_id}-{path.prompt_id}-{path.token_id}-path",
            "batchId": path.batch_id,
            "promptId": path.prompt_id,
            "promptText": path.prompt_text,
            "promptPreview": _prompt_preview(path.prompt_text),
            "promptPreviewList": [_prompt_preview(path.prompt_text)] if _prompt_preview(path.prompt_text) else [],
            "tokenId": path.token_id,
            "tokenIndex": path.token_id,
            "points": points,
            "nodes": [_serializable_path_node(node) for node in path.nodes],
            "edges": [
                {
                    "runId": edge.run_id,
                    "batchId": edge.batch_id,
                    "promptId": edge.prompt_id,
                    "tokenId": edge.token_id,
                    "tokenIndex": edge.token_id,
                    "promptText": edge.prompt_text,
                    "promptPreview": _prompt_preview(edge.prompt_text),
                    "fromLayer": edge.from_layer,
                    "toLayer": edge.to_layer,
                    "fromNodeId": edge.from_node_id,
                    "toNodeId": edge.to_node_id,
                    "weight": edge.weight,
                    "method": edge.method,
                    "confidence": edge.confidence,
                    **_style_for_edge(prompt_styles, edge),
                }
                for edge in path.edges
            ],
            "branches": branches,
            "strength": sum(point["activationValue"] for point in points) / len(points) if points else 0.0,
            "frequency": len(points),
            "tokenRange": f"{path.token_id}..{path.token_id}" if path.token_id is not None else "",
            "outputToken": points[0]["token"] if points else "",
            "activationSummary": f"{len(points)} traced layers for prompt {path.prompt_id}, token {path.token_id}",
            "attributionScore": max((point["activationValue"] for point in points), default=0.0),
            "confidence": path.path_confidence,
            "pathMethod": "top_activation_per_layer",
            "visualizationMode": points[0]["visualizationMode"] if points else "unavailable",
            "approximationReason": "" if points and points[0]["real"] else "dominant path is approximated from top-k dimensions; prompt/token identity is preserved",
            **path_style,
        })
    return path_rows


def _resolve_compare_prompt_ids(rows: list[dict[str, Any]], selected_prompt: Any, compare_prompt: Any) -> tuple[Any, Any]:
    if selected_prompt is None or compare_prompt is None:
        prompt_ids = sorted({row.get("prompt_id") for row in rows if row.get("prompt_id") is not None}, key=lambda value: str(value))
        if len(prompt_ids) >= 2:
            selected_prompt = prompt_ids[0]
            compare_prompt = prompt_ids[1]
    return selected_prompt, compare_prompt


def _compare_prompt_layer_deltas(rows: list[dict[str, Any]], selected_prompt: Any, compare_prompt: Any) -> list[dict[str, Any]]:
    left: dict[tuple[int, int | None], float] = {}
    right: dict[tuple[int, int | None], float] = {}
    for row in rows:
        key = (_int_or_none(row.get("layer")) or 0, _int_or_none(row.get("token_index", row.get("token_id"))))
        if _string_id(row.get("prompt_id")) == _string_id(selected_prompt):
            left[key] = max(left.get(key, 0.0), _row_activation(row))
        if _string_id(row.get("prompt_id")) == _string_id(compare_prompt):
            right[key] = max(right.get(key, 0.0), _row_activation(row))
    deltas = [
        {
            "layer": layer,
            "tokenId": token_id,
            "selectedPromptId": selected_prompt,
            "comparePromptId": compare_prompt,
            "selectedActivation": left.get((layer, token_id), 0.0),
            "compareActivation": right.get((layer, token_id), 0.0),
            "deltaActivation": left.get((layer, token_id), 0.0) - right.get((layer, token_id), 0.0),
        }
        for layer, token_id in sorted(set(left) | set(right))
    ]
    return deltas


def _prompt_activation_set(
    rows: list[dict[str, Any]],
    prompt_id: Any,
    *,
    data_mode: str,
    hidden_size: int,
    top_k: int,
) -> dict[tuple[int, str], ActivationNode]:
    nodes: dict[tuple[int, str], ActivationNode] = {}
    if prompt_id is None:
        return nodes
    for row in rows:
        if _string_id(row.get("prompt_id")) != _string_id(prompt_id):
            continue
        for node in _row_nodes(row, data_mode, hidden_size, top_k):
            key = (node.layer, node.node_id)
            if key not in nodes or node.activation > nodes[key].activation:
                nodes[key] = node
    return nodes


def _compare_marker(
    node: ActivationNode,
    *,
    relation: str,
    prompt_role: str,
    normalized: float,
    is_minor: bool,
    annotations: dict[str, Any],
    model_meta: dict[str, Any],
) -> dict[str, Any]:
    is_a = prompt_role == "A"
    color = COMPARE_UNIQUE_A_COLOR if is_a else COMPARE_UNIQUE_B_COLOR
    rgb = COMPARE_UNIQUE_A_RGB if is_a else COMPARE_UNIQUE_B_RGB
    match = get_annotations_for_node(
        model_meta,
        node.layer,
        node.cluster_id,
        node.node_id,
        node.node_range,
        annotations=annotations,
    )
    compact = compact_annotation_match(match) if match.get("annotations") else _empty_annotation_fields()
    tags = compact.get("annotationTags") if isinstance(compact.get("annotationTags"), list) else []
    note = str(compact.get("annotationNote") or "")
    return {
        "markerId": f"{prompt_role}:{node.node_id}:{node.prompt_id}:{node.token_id}",
        "relation": relation,
        "promptRole": prompt_role,
        "promptId": node.prompt_id,
        "promptName": f"prompt {node.prompt_id}",
        "promptLabel": node.prompt_label,
        "promptText": node.prompt_text,
        "promptPreview": _prompt_preview(node.prompt_text),
        "batchId": node.batch_id,
        "tokenId": node.token_id,
        "tokenIndex": node.token_id,
        "layer": node.layer,
        "layerId": f"L{node.layer}",
        "nodeId": node.node_id,
        "groupId": node.node_id,
        "clusterId": node.cluster_id,
        "nodeRange": node.node_range,
        "activation": node.activation,
        "activationValue": node.activation,
        "normalizedActivation": normalized,
        "normalizationScope": "selected_prompt_pair_peak",
        "tags": tags,
        "notes": note,
        "annotationTags": tags,
        "annotationNote": note,
        "markerColor": color,
        "markerRgb": rgb,
        "markerShape": "circle" if is_a else "diamond",
        "markerSize": 4.2 if is_minor else 7.2,
        "markerOpacity": 0.48 if is_minor else 0.92,
        "isMinor": is_minor,
        "isDelta": True,
        "isProjected": True,
        "confidence": node.confidence,
        "confidenceLabel": _confidence_label(node.mode, node.confidence),
        "dataMode": node.mode,
        "traceSource": node.trace_source,
        "approximationReason": "" if node.real else "top-k dimension node approximates a cluster because full vectors were unavailable",
        "y": node.y,
    }


def _compare_node_row(node: ActivationNode, normalized: float) -> dict[str, Any]:
    return {
        "promptId": node.prompt_id,
        "batchId": node.batch_id,
        "tokenId": node.token_id,
        "tokenIndex": node.token_id,
        "layer": node.layer,
        "layerId": f"L{node.layer}",
        "nodeId": node.node_id,
        "clusterId": node.cluster_id,
        "nodeRange": node.node_range,
        "activation": node.activation,
        "activationValue": node.activation,
        "normalizedActivation": normalized,
        "promptName": f"prompt {node.prompt_id}",
        "promptPreview": _prompt_preview(node.prompt_text),
        "dataMode": node.mode,
        "traceSource": node.trace_source,
        "confidence": node.confidence,
        "confidenceLabel": _confidence_label(node.mode, node.confidence),
    }


def _main_path_node_ids(nodes: dict[tuple[int, str], ActivationNode]) -> set[str]:
    best_by_layer: dict[int, ActivationNode] = {}
    for node in nodes.values():
        if node.layer not in best_by_layer or node.activation > best_by_layer[node.layer].activation:
            best_by_layer[node.layer] = node
    return {node.node_id for node in best_by_layer.values()}


def _compare_prompts(
    rows: list[dict[str, Any]],
    selected_prompt: Any,
    compare_prompt: Any,
    *,
    data_mode: str = "unavailable",
    hidden_size: int = 0,
    top_k: int = DEFAULT_TOP_K,
    compare_activation_threshold: float = COMPARE_DEFAULT_NORMALIZED_THRESHOLD,
    hide_common: bool = False,
    annotations: dict[str, Any] | None = None,
    model_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    selected_prompt, compare_prompt = _resolve_compare_prompt_ids(rows, selected_prompt, compare_prompt)
    deltas = _compare_prompt_layer_deltas(rows, selected_prompt, compare_prompt)
    annotations = annotations or {}
    model_meta = model_meta or {}
    threshold = _float_or_zero(compare_activation_threshold)
    if threshold <= 0.0 and compare_activation_threshold is None:
        threshold = COMPARE_DEFAULT_NORMALIZED_THRESHOLD
    threshold = max(0.0, min(1.0, threshold))
    base = {
        "mode": "same_batch_prompt_compare",
        "selectedPromptId": selected_prompt,
        "comparePromptId": compare_prompt,
        "deltas": deltas,
        "legend": [
            {"label": "Unique to Prompt A", "color": COMPARE_UNIQUE_A_COLOR, "relation": "unique_to_a"},
            {"label": "Unique to Prompt B", "color": COMPARE_UNIQUE_B_COLOR, "relation": "unique_to_b"},
        ] + ([] if hide_common else [
            {"label": "Overlap", "color": COMPARE_OVERLAP_COLOR, "relation": "overlap"},
        ]),
        "hideCommon": hide_common,
        "thresholdsUsed": {
            "normalizedActivation": threshold,
            "minorNormalizedActivation": COMPARE_MINOR_NORMALIZED_THRESHOLD,
            "overlap": "exact_node_id",
            "topK": top_k,
        },
        "overlapNodes": [],
        "visibleCommonNodeIds": [],
        "hiddenCommonBelowThreshold": [],
        "uniqueToA": [],
        "uniqueToB": [],
        "minorUniqueToA": [],
        "minorUniqueToB": [],
        "hiddenUniqueToA": [],
        "hiddenUniqueToB": [],
        "comparisonMarkers": [],
        "counts": {
            "overlap": 0,
            "uniqueToA": 0,
            "uniqueToB": 0,
            "minorUniqueToA": 0,
            "minorUniqueToB": 0,
            "hiddenUniqueToA": 0,
            "hiddenUniqueToB": 0,
            "hiddenCommonBelowThreshold": 0,
        },
    }
    if selected_prompt is None or compare_prompt is None:
        return {
            **base,
            "supported": False,
            "unavailableReason": "Prompt comparison requires two prompts in the selected batch artifact.",
        }
    if data_mode not in {"real_vectors", "top_dims_approx"}:
        return {
            **base,
            "supported": False,
            "unavailableReason": "Node-level prompt comparison requires prompt-level vector or top-dimension trace rows.",
        }

    left = _prompt_activation_set(rows, selected_prompt, data_mode=data_mode, hidden_size=hidden_size, top_k=top_k)
    right = _prompt_activation_set(rows, compare_prompt, data_mode=data_mode, hidden_size=hidden_size, top_k=top_k)
    peak = max(
        [node.activation for node in left.values()]
        + [node.activation for node in right.values()]
        + [0.0]
    )

    def normalized(node: ActivationNode) -> float:
        return node.activation / peak if peak > 0 else 0.0

    overlap_keys = sorted(set(left) & set(right), key=lambda item: (item[0], item[1]))
    unique_a_keys = sorted(set(left) - set(right), key=lambda item: (item[0], item[1]))
    unique_b_keys = sorted(set(right) - set(left), key=lambda item: (item[0], item[1]))
    main_path_node_ids = _main_path_node_ids(left) | _main_path_node_ids(right)
    overlap_nodes = []
    hidden_common_below_threshold = []
    visible_common_node_ids: set[str] = set()
    for key in overlap_keys:
        left_node = left[key]
        right_node = right[key]
        norm = max(normalized(left_node), normalized(right_node))
        row = _compare_node_row(left_node, norm)
        row["mainPath"] = left_node.node_id in main_path_node_ids
        overlap_nodes.append(row)
        if not hide_common and (row["mainPath"] or norm >= threshold):
            visible_common_node_ids.add(left_node.node_id)
        else:
            hidden_common_below_threshold.append(row)
    unique_to_a = []
    unique_to_b = []
    minor_unique_to_a = []
    minor_unique_to_b = []
    hidden_unique_to_a = []
    hidden_unique_to_b = []
    markers = []
    for key in unique_a_keys:
        node = left[key]
        norm = normalized(node)
        is_minor = norm <= COMPARE_MINOR_NORMALIZED_THRESHOLD
        relation = "minor_unique_to_a" if is_minor else "unique_to_a"
        row = _compare_node_row(node, norm)
        if is_minor:
            minor_unique_to_a.append(row)
        else:
            unique_to_a.append(row)
        if norm >= threshold:
            markers.append(_compare_marker(
                node,
                relation=relation,
                prompt_role="A",
                normalized=norm,
                is_minor=is_minor,
                annotations=annotations,
                model_meta=model_meta,
            ))
        else:
            hidden_unique_to_a.append(row)
    for key in unique_b_keys:
        node = right[key]
        norm = normalized(node)
        is_minor = norm <= COMPARE_MINOR_NORMALIZED_THRESHOLD
        relation = "minor_unique_to_b" if is_minor else "unique_to_b"
        row = _compare_node_row(node, norm)
        if is_minor:
            minor_unique_to_b.append(row)
        else:
            unique_to_b.append(row)
        if norm >= threshold:
            markers.append(_compare_marker(
                node,
                relation=relation,
                prompt_role="B",
                normalized=norm,
                is_minor=is_minor,
                annotations=annotations,
                model_meta=model_meta,
            ))
        else:
            hidden_unique_to_b.append(row)

    layer_deltas: dict[int, dict[str, Any]] = {}
    for marker in markers:
        layer = int(marker["layer"])
        entry = layer_deltas.setdefault(layer, {"layer": layer, "uniqueToA": 0, "uniqueToB": 0, "minorUniqueToA": 0, "minorUniqueToB": 0})
        if marker["relation"] == "unique_to_a":
            entry["uniqueToA"] += 1
        elif marker["relation"] == "unique_to_b":
            entry["uniqueToB"] += 1
        elif marker["relation"] == "minor_unique_to_a":
            entry["minorUniqueToA"] += 1
        elif marker["relation"] == "minor_unique_to_b":
            entry["minorUniqueToB"] += 1

    return {
        **base,
        "supported": True,
        "unavailableReason": "",
        "dataMode": data_mode,
        "overlapNodes": overlap_nodes,
        "visibleCommonNodeIds": sorted(visible_common_node_ids, key=_node_id_sort_key),
        "hiddenCommonBelowThreshold": hidden_common_below_threshold,
        "uniqueToA": unique_to_a,
        "uniqueToB": unique_to_b,
        "minorUniqueToA": minor_unique_to_a,
        "minorUniqueToB": minor_unique_to_b,
        "hiddenUniqueToA": hidden_unique_to_a,
        "hiddenUniqueToB": hidden_unique_to_b,
        "mainPathNodeIds": sorted(main_path_node_ids, key=_node_id_sort_key),
        "layerDeltas": [layer_deltas[layer] for layer in sorted(layer_deltas)],
        "comparisonMarkers": sorted(markers, key=lambda marker: (int(marker["layer"]), str(marker["nodeId"]), str(marker["promptRole"]))),
        "counts": {
            "overlap": len(overlap_nodes),
            "uniqueToA": len([marker for marker in markers if marker.get("relation") == "unique_to_a"]),
            "uniqueToB": len([marker for marker in markers if marker.get("relation") == "unique_to_b"]),
            "minorUniqueToA": len(minor_unique_to_a),
            "minorUniqueToB": len(minor_unique_to_b),
            "hiddenUniqueToA": len(hidden_unique_to_a),
            "hiddenUniqueToB": len(hidden_unique_to_b),
            "hiddenCommonBelowThreshold": len(hidden_common_below_threshold),
        },
    }


_NODE_ID_PATTERN = re.compile(r"^L(-?\d+)-N(\d+)$")


def _compare_marker_lists(payload: dict[str, Any]) -> list[list[dict[str, Any]]]:
    compare = payload.get("comparePrompts") if isinstance(payload.get("comparePrompts"), dict) else {}
    lists = []
    for field_name in ("comparisonMarkers", "overlapNodes", "uniqueToA", "uniqueToB", "minorUniqueToA", "minorUniqueToB", "hiddenUniqueToA", "hiddenUniqueToB"):
        value = compare.get(field_name)
        if isinstance(value, list):
            lists.append([item for item in value if isinstance(item, dict)])
    return lists


def _rank_layout_positions(payload: dict[str, Any]) -> dict[str, float]:
    """Per layer, order nodes by peak |activation| (strongest on top) and space
    them evenly. Raw hidden-dimension indices carry no meaning as positions, so
    the default dimension-indexed y produced arbitrary scatter."""
    strength: dict[int, dict[str, tuple[float, int]]] = {}

    def note(node_id: Any, value: Any) -> None:
        match = _NODE_ID_PATTERN.match(str(node_id or ""))
        if not match:
            return
        magnitude = abs(_float_or_zero(value))
        bucket = strength.setdefault(int(match.group(1)), {})
        key = str(node_id)
        current = bucket.get(key)
        if current is None or magnitude > current[0]:
            bucket[key] = (magnitude, int(match.group(2)))

    for group in payload.get("nodeGroups") or []:
        note(group.get("nodeId"), group.get("activationValue"))
    for path in payload.get("activationPaths") or []:
        for point in path.get("points") or []:
            note(point.get("nodeId"), point.get("activationValue"))
        for branch in path.get("branches") or []:
            note(branch.get("nodeId"), branch.get("activationValue"))
    for cell in payload.get("heatmap") or []:
        note(cell.get("nodeId"), cell.get("activationMax"))
    for markers in _compare_marker_lists(payload):
        for marker in markers:
            note(marker.get("nodeId"), marker.get("activationValue", marker.get("activation")))

    positions: dict[str, float] = {}
    for bucket in strength.values():
        ordered = sorted(bucket.items(), key=lambda item: (-item[1][0], item[1][1]))
        count = len(ordered)
        for rank, (node_id, _info) in enumerate(ordered):
            positions[node_id] = 0.5 if count <= 1 else 0.05 + (rank / (count - 1)) * 0.90
    return positions


def _apply_rank_layout_to_payload(payload: dict[str, Any]) -> None:
    positions = _rank_layout_positions(payload)
    if not positions:
        return

    def reposition(row: dict[str, Any], id_field: str = "nodeId", y_field: str = "y") -> None:
        y = positions.get(str(row.get(id_field) or ""))
        if y is not None:
            row[y_field] = y

    for group in payload.get("nodeGroups") or []:
        reposition(group, y_field="yPosition")
    for path in payload.get("activationPaths") or []:
        for point in path.get("points") or []:
            reposition(point)
        for branch in path.get("branches") or []:
            reposition(branch)
        for node in path.get("nodes") or []:
            reposition(node, id_field="node_id")
        for edge in path.get("edges") or []:
            _reweight_projected_edge(edge, positions)
    for cell in payload.get("heatmap") or []:
        reposition(cell)
    for markers in _compare_marker_lists(payload):
        for marker in markers:
            reposition(marker)
    for edge in payload.get("activationEdges") or []:
        _reweight_projected_edge(edge, positions)


def _reweight_projected_edge(edge: dict[str, Any], positions: dict[str, float]) -> None:
    if edge.get("method") != "nearest_projected_position":
        return
    from_y = positions.get(str(edge.get("fromNodeId") or ""))
    to_y = positions.get(str(edge.get("toNodeId") or ""))
    if from_y is None or to_y is None:
        return
    edge["weight"] = max(0.0, 1.0 - abs(from_y - to_y))


def build_activation_map_payload(
    artifact: dict,
    summary: dict,
    local_model_context: dict | None = None,
    selected_layer: int | None = None,
    selected_group: str | None = None,
    selected_batch: str | None = None,
    *,
    backend_info: dict[str, Any] | None = None,
    ui_selected_model_path: str | None = None,
    ui_selected_model_name: str | None = None,
    backend_process_model_path: str | None = None,
    active_model_fingerprint: str | None = None,
    visualization_mode: str | None = None,
    selected_prompt: Any = None,
    selected_token: int | None = None,
    token_selection_mode: str = "final_prompt_token",
    all_token_path_limit: int = ALL_PROMPT_TOKEN_PATH_LIMIT,
    compare_prompt: Any = None,
    top_k: int = DEFAULT_TOP_K,
    compare_activation_threshold: float = COMPARE_DEFAULT_NORMALIZED_THRESHOLD,
    compare_hide_common: bool = True,
    background_opacity: float = 0.24,
    edge_threshold: float = 0.0,
    show_aggregate_heatmap: bool = False,
    show_secondary_branches: bool = True,
    individual_token_colors: bool = False,
    developer_diagnostics: bool = False,
    node_layout: str = "activation_rank",
    annotations_path: str | Path | None = None,
) -> dict:
    backend = str(artifact.get("backend") or summary.get("backend") or "llama.cpp")
    model_meta = build_model_meta(summary, local_model_context, backend)
    activation_map = build_activation_map(
        artifact,
        summary,
        local_model_context,
        backend_info=backend_info,
        ui_selected_model_path=ui_selected_model_path,
        ui_selected_model_name=ui_selected_model_name,
        backend_process_model_path=backend_process_model_path,
        active_model_fingerprint=active_model_fingerprint,
        visualization_mode=visualization_mode,
        selected_prompt=selected_prompt,
        selected_token=selected_token,
        token_selection_mode=token_selection_mode,
        all_token_path_limit=all_token_path_limit,
        compare_prompt=compare_prompt,
        top_k=top_k,
    )
    data_mode = activation_map.diagnostics.get("dataMode", "unavailable")
    render_bounds = activation_map.render_bounds or resolve_render_layers(artifact, backend_info, model_meta)
    model_meta["visualizationMode"] = activation_map.mode
    model_meta["dataMode"] = data_mode
    available_trace_rows = _available_rows(_artifact_trace_rows(artifact))
    hidden_size = _hidden_size(available_trace_rows, model_meta)

    batches = _batch_rows(artifact)
    layers = _layer_rows(render_bounds, activation_map.nodes, data_mode)
    if layers:
        valid_selected_layer = _nearest_render_layer(selected_layer, render_bounds.layer_ids)
        for layer in layers:
            layer["selected"] = layer["index"] == valid_selected_layer
    prompt_color_plan = _build_path_color_plan(
        activation_map.mode,
        activation_map.token_selection_mode,
        activation_map.paths,
        individual_token_colors=individual_token_colors,
    )
    prompt_styles = prompt_color_plan["stylesByPrompt"]
    node_groups = _node_group_rows(activation_map.nodes, prompt_styles)
    annotations = load_annotations(annotations_path)
    _apply_annotation_matches(model_meta, node_groups, activation_map.heatmap, annotations)
    edge_rows = _edge_rows(activation_map.paths, prompt_styles)
    activation_paths = _path_rows(activation_map.paths, render_bounds, prompt_styles)

    selected_layer_row = next((layer for layer in layers if layer.get("selected")), layers[0] if layers else None)
    selected_group_row = next((group for group in node_groups if group["groupId"] == selected_group), None)
    if selected_group_row is not None:
        selected_group_layer = selected_group_row.get("layerId")
        selected_group_layer_row = next((layer for layer in layers if layer.get("layerId") == selected_group_layer), None)
        if selected_group_layer_row is not None:
            selected_layer_row = selected_group_layer_row
            for layer in layers:
                layer["selected"] = layer.get("layerId") == selected_group_layer
    if selected_group_row is None and selected_layer_row:
        selected_group_row = next((group for group in node_groups if group["layerId"] == selected_layer_row["layerId"]), None)
    if selected_group_row is None and node_groups:
        selected_group_row = node_groups[0]
    batch_lookup = {batch["batchId"]: batch for batch in batches}
    selected_batch_id = selected_batch if selected_batch in batch_lookup else (activation_map.selected_batch_id or (batches[0]["batchId"] if batches else None))
    selected_batch_row = batch_lookup.get(selected_batch_id) if selected_batch_id else None
    box2_diagnostics = _box2_diagnostics(
        selected_layer_row,
        node_groups,
        mode=activation_map.mode,
        prompt_color_mode=prompt_color_plan["mode"],
    )
    box2_ordering = build_box2_ordering(node_groups)

    compare_data = _compare_prompts(
        available_trace_rows,
        selected_prompt,
        compare_prompt,
        data_mode=data_mode,
        hidden_size=hidden_size,
        top_k=top_k,
        compare_activation_threshold=compare_activation_threshold,
        hide_common=compare_hide_common,
        annotations=annotations,
        model_meta=model_meta,
    ) if activation_map.mode == "compare_prompts" else {"deltas": [], "comparisonMarkers": []}
    if activation_map.mode == "compare_prompts":
        compare_prompt_ids = [
            compare_data.get("selectedPromptId"),
            compare_data.get("comparePromptId"),
        ]
        prompt_color_plan = _build_prompt_color_plan(activation_map.mode, compare_prompt_ids)
        compare_styles = prompt_color_plan["stylesByPrompt"]
        selected_style = _style_for_prompt(compare_styles, compare_data.get("selectedPromptId"))
        compare_style = _style_for_prompt(compare_styles, compare_data.get("comparePromptId"))
        compare_data = {
            **compare_data,
            "selectedPromptColor": selected_style["promptColor"],
            "comparePromptColor": compare_style["promptColor"],
            "promptColors": {
                selected_style["promptKey"]: selected_style,
                compare_style["promptKey"]: compare_style,
            },
        }
    legend_entries, legend_more_count = _legend_entries(prompt_color_plan["entries"], activation_paths, batches)

    diagnostics = {
        **activation_map.diagnostics,
        "selectedBatch": selected_batch_row,
        "selectedLayer": selected_layer_row,
        "selectedGroup": selected_group_row,
        "activationValue": (selected_group_row or {}).get("activationValue", 0.0),
        "attributionScore": (selected_group_row or {}).get("attributionScore", 0.0),
        "confidence": (selected_group_row or {}).get("confidence", 0.0),
        "visualizationMode": activation_map.mode,
        "mode": activation_map.mode,
        "dataMode": data_mode,
        "sourceToken": "",
        "destinationToken": (selected_batch_row or {}).get("outputToken", ""),
        "topContributingHeads": [],
        "topContributingFeatures": [],
        "modelMeta": model_meta,
        "captureTimestamp": artifact.get("created_at") or datetime.now(timezone.utc).isoformat(),
        "runId": activation_map.run_id,
        "model": activation_map.model,
        "layerCount": activation_map.layer_count,
        "edgeCount": len(edge_rows),
        "nodeCount": len(node_groups),
        "promptColorMode": prompt_color_plan["mode"],
        "promptColorCount": prompt_color_plan["count"],
        "paletteSize": prompt_color_plan["paletteSize"],
        "colorsReused": prompt_color_plan["colorsReused"],
        "individualTokenColors": individual_token_colors,
        "box2": box2_diagnostics,
    }
    if prompt_color_plan["colorsReused"]:
        reuse_warning = f"Prompt path palette reused after {prompt_color_plan['paletteSize']} colors; tooltips identify exact prompts."
        if reuse_warning not in diagnostics.get("warnings", []):
            diagnostics["warnings"] = [*diagnostics.get("warnings", []), reuse_warning]
    diagnostics.update({
        "rows": diagnostics.get("rows", 0),
        "maxLayer": max((int(layer) for layer in diagnostics.get("rows_per_layer", {}) if str(layer).isdigit()), default=None),
        "fieldsPresent": diagnostics.get("fields_present", []),
        "vectorsPresent": diagnostics.get("vectors_present", False),
        "includeVectorsResponse": diagnostics.get("include_vectors_response", False),
        "traceSource": diagnostics.get("trace_source", ""),
        "tokenRangesPresent": diagnostics.get("token_ranges_present", False),
        "nodeRangesPresent": diagnostics.get("node_ranges_present", False),
        "activationMagnitudesPresent": diagnostics.get("activation_magnitudes_present", False),
        "pathEdgeDataExists": diagnostics.get("path_edge_data_exists", False),
        "rendererMode": activation_map.mode,
    })
    patch_meta = artifact.get("activation_patch") or artifact.get("activationPatch")
    if isinstance(patch_meta, dict):
        diagnostics["activationPatch"] = patch_meta

    payload = {
        "mode": activation_map.mode,
        "dataMode": data_mode,
        "modelMeta": model_meta,
        "batches": batches,
        "layers": layers,
        "nodeGroups": node_groups,
        "activationEdges": edge_rows,
        "activationPaths": activation_paths,
        "heatmap": activation_map.heatmap,
        "comparePrompts": compare_data,
        "promptColorLegend": legend_entries,
        "promptColorLegendMoreCount": legend_more_count,
        "box2Ordering": box2_ordering,
        "promptLegendPanel": {
            "title": "Individual token colors" if prompt_color_plan["mode"] == "path_palette" else "Prompt paths",
            "placement": "external_below_graph",
            "entries": legend_entries,
            "moreCount": legend_more_count,
            "colorsReused": prompt_color_plan["colorsReused"],
            "selectedPromptId": activation_map.selected_prompt_id,
            "supportsClickSelection": False,
            "clickSelectionReason": "Streamlit iframe renderer does not expose prompt click events to session state.",
        },
        "diagnostics": diagnostics,
        "rendererOptions": {
            "visualizationMode": activation_map.mode,
            "selectedPromptId": activation_map.selected_prompt_id,
            "selectedBatchId": activation_map.selected_batch_id,
            "selectedTokenId": activation_map.selected_token_id,
            "tokenSelectionMode": activation_map.token_selection_mode,
            "topK": top_k,
            "compareActivationThreshold": compare_activation_threshold,
            "backgroundOpacity": background_opacity,
            "edgeThreshold": edge_threshold,
            "showAggregateHeatmap": show_aggregate_heatmap,
            "showSecondaryBranches": show_secondary_branches,
            "individualTokenColors": individual_token_colors,
            "developerDiagnostics": developer_diagnostics,
            "nodeLayout": node_layout,
            "box2ArrangementMode": box2_ordering["defaultMode"],
        },
        "visualizationMode": activation_map.mode,
        "unavailableReason": diagnostics.get("unavailableReason", ""),
    }
    if node_layout == "activation_rank":
        _apply_rank_layout_to_payload(payload)
        payload["box2Ordering"] = build_box2_ordering(payload["nodeGroups"])
        payload["rendererOptions"]["box2ArrangementMode"] = payload["box2Ordering"]["defaultMode"]
    payload["activationEdges"] = [
        edge for edge in payload["activationEdges"] if edge.get("weight", 0.0) >= edge_threshold
    ]
    selected_details = build_selected_node_details(payload, selected_group_row)
    payload["selectedNodeDetails"] = selected_details
    payload["diagnostics"]["selectedNodeDetails"] = selected_details
    if isinstance(patch_meta, dict):
        payload["activationPatch"] = patch_meta
    return payload


def _inspect_latest() -> None:
    artifacts = latest_run_artifacts(limit=25)
    if not artifacts:
        print(json.dumps({"error": "no run artifacts found"}, indent=2))
        return
    artifact = None
    for candidate in artifacts:
        loaded = load_run_artifact(candidate["artifact_path"])
        if _available_rows(_artifact_trace_rows(loaded)):
            artifact = loaded
            break
    if artifact is None:
        artifact = load_run_artifact(artifacts[0]["artifact_path"])
    payload = build_activation_map_payload(artifact, artifact.get("summary", {}))
    report = inspect_trace_artifact(artifact, artifact.get("summary", {}))
    report["node_count"] = len(payload.get("nodeGroups", []))
    report["edge_count"] = len(payload.get("activationEdges", []))
    report["path_count"] = len(payload.get("activationPaths", []))
    report["renderer_mode"] = payload.get("visualizationMode")
    report["warnings"] = payload.get("diagnostics", {}).get("warnings", [])
    print(json.dumps(report, indent=2, sort_keys=True))


def _latest_trace_artifact() -> dict[str, Any]:
    artifacts = latest_run_artifacts(limit=25)
    if not artifacts:
        return {}
    for candidate in artifacts:
        loaded = load_run_artifact(candidate["artifact_path"])
        if _available_rows(_artifact_trace_rows(loaded)):
            return loaded
    return load_run_artifact(artifacts[0]["artifact_path"])


def _diagnose_model_layers(base_url: str, model_alias: str | None, ui_selected_model_path: str | None) -> None:
    from .llama_client import get_glass_info
    from .model_context import local_gguf_context

    backend_info: dict[str, Any] = {}
    backend_error = ""
    try:
        backend_info = get_glass_info(base_url, model_alias=model_alias or None)
    except Exception as exc:
        backend_error = str(exc)

    backend_process_model_path = managed_backend_process_model_path()
    backend_info_model_path = _backend_model_path(backend_info)
    active_model_path = backend_process_model_path or backend_info_model_path
    selected_model_path = ui_selected_model_path or active_model_path
    local_context = local_gguf_context(selected_model_path, model_alias or "", "llama.cpp") if selected_model_path else {}

    artifact = _latest_trace_artifact()
    summary = artifact.get("summary", {}) if isinstance(artifact.get("summary"), dict) else {}
    payload: dict[str, Any] = {}
    if artifact:
        payload = build_activation_map_payload(
            artifact,
            summary,
            local_model_context=local_context,
            backend_info=backend_info,
            ui_selected_model_path=selected_model_path,
            ui_selected_model_name=model_alias or "",
            backend_process_model_path=backend_process_model_path,
        )
    diagnostics = dict(payload.get("diagnostics", {})) if payload else trace_layer_diagnostics(
        {},
        {},
        backend_info=backend_info,
        local_model_context=local_context,
        ui_selected_model_path=selected_model_path,
        ui_selected_model_name=model_alias or "",
        backend_process_model_path=backend_process_model_path,
    )
    metadata = local_context.get("metadata") if isinstance(local_context, dict) else {}
    metadata = metadata if isinstance(metadata, dict) else {}
    requested = _layer_ids_from_requested_summary(summary)
    returned = diagnostics.get("rendererLayerIds") if not artifact else _layer_ids_from_rows(_available_rows(_artifact_trace_rows(artifact)))
    returned = returned if isinstance(returned, list) else []
    report = {
        "activeModelPath": active_model_path,
        "uiSelectedModelPath": selected_model_path,
        "backendModelPath": backend_info_model_path,
        "backendProcessModelPath": backend_process_model_path,
        "backendInfoError": backend_error,
        "ggufArchitecture": local_context.get("architecture"),
        "ggufName": metadata.get("general.name"),
        "ggufLayerCount": local_context.get("block_count"),
        "ggufTraceLayerCount": local_context.get("trace_layer_count"),
        "ggufNextnPredictLayers": local_context.get("nextn_predict_layers"),
        "backendInfoLayerCount": _layer_count_from_backend_info(backend_info),
        "traceRequestedLayers": requested,
        "traceReturnedLayers": returned,
        "rendererLayerCount": diagnostics.get("rendererLayerCount"),
        "renderLayerSource": diagnostics.get("renderLayerSource"),
        "staleCacheSuspected": diagnostics.get("staleCacheSuspected"),
        "mismatchSummary": diagnostics.get("mismatchSummary"),
        **diagnostics,
    }
    print(json.dumps(report, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect Glass Skull activation map artifacts.")
    parser.add_argument("--inspect-latest", action="store_true", help="print schema and map diagnostics for the latest run artifact")
    parser.add_argument("--diagnose-model-layers", action="store_true", help="print active model/layer diagnostics")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080", help="llama.cpp base URL for diagnostics")
    parser.add_argument("--model-alias", default="", help="model alias to pass to /glass-skull/info")
    parser.add_argument("--ui-selected-model-path", default="", help="UI-selected GGUF path to compare against backend identity")
    args = parser.parse_args()
    if args.inspect_latest:
        _inspect_latest()
    elif args.diagnose_model_layers:
        _diagnose_model_layers(args.base_url, args.model_alias, args.ui_selected_model_path)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
