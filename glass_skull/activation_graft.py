"""Activation Graft: contrast-pair concept vectors applied as steering.

Workflow: prompt pairs in -> per-layer delta (positive - negative) averaged
across pairs -> apply to new prompts through the existing hook-level direct
activation steering path using per-target deltas (top-K dims per middle
layer), compare baseline vs steered output.

This is deliberately separate from the node-mapping workflow and reuses the
llama.cpp backend hooks as-is; no new inference paths.
"""
from __future__ import annotations

import difflib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .config import DATA_DIR
from .llama_client import chat_completion, trace_glass_prompt

GRAFT_DIR = DATA_DIR / "activation_graft"
CONCEPT_DIR = GRAFT_DIR / "concepts"
RUN_DIR = GRAFT_DIR / "runs"

TOP_DIMS_PER_LAYER = 64

# Live-calibrated on gemma-4 26B: the raw last-token contrast delta applied
# across ~10 middle layers compounds hard. 1.0x of the measured delta produces
# gibberish; ~0.3x changes tone while staying coherent; ~0.5x starts breaking
# down. Mode multipliers below are scaled by this base.
BASE_APPLY_SCALE = 0.3

STEERING_MODES = {
    "difference": 1.0,
    "inverse": -1.0,
    "light_blend": 0.5,
    "strong_blend": 1.5,
}
MODE_LABELS = {
    "difference": "Apply difference",
    "inverse": "Apply inverse",
    "light_blend": "Blend lightly",
    "strong_blend": "Blend strongly",
}
SCOPE_LABELS = {
    "generated": "Generation only",
    "all": "Prompt + generation",
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _slug(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", str(text or "").strip()).strip("-").lower()
    return slug or "concept"


def middle_layers(layer_count: int) -> list[int]:
    """Middle 40% to 70% of the model depth."""
    count = max(1, int(layer_count))
    start = max(0, int(count * 0.40))
    end = min(count - 1, int(count * 0.70))
    return list(range(start, end + 1)) if end >= start else [count // 2]


def parse_prompt_pairs(positive_text: str, negative_text: str) -> list[dict[str, str]]:
    positives = [line.strip() for line in str(positive_text or "").splitlines() if line.strip()]
    negatives = [line.strip() for line in str(negative_text or "").splitlines() if line.strip()]
    if not positives or not negatives:
        raise ValueError("Enter at least one positive and one negative prompt.")
    if len(positives) != len(negatives):
        raise ValueError(f"Prompt pair mismatch: {len(positives)} positive vs {len(negatives)} negative lines.")
    return [
        {"id": index, "label": f"pair-{index}", "positive_prompt": pos, "negative_prompt": neg}
        for index, (pos, neg) in enumerate(zip(positives, negatives))
    ]


def _final_token_vectors(trace: dict[str, Any]) -> dict[int, list[float]]:
    """Per layer, the resid_pre vector at the final prompt token."""
    best: dict[int, tuple[int, list[float]]] = {}
    for row in trace.get("layer_inputs") or []:
        vector = row.get("vector")
        layer = row.get("layer")
        token = row.get("token_index", row.get("token_id"))
        if not isinstance(vector, list) or layer is None or token is None:
            continue
        layer = int(layer)
        token = int(token)
        if layer not in best or token > best[layer][0]:
            best[layer] = (token, vector)
    return {layer: vector for layer, (_token, vector) in best.items()}


def build_concept(
    base_url: str,
    label: str,
    pairs: list[dict[str, str]],
    layer_count: int,
    model_alias: str | None = None,
    model_label: str = "",
    progress: Callable[[str], None] | None = None,
    max_new_tokens: int = 64,
    trace_fn: Callable[..., dict[str, Any]] = trace_glass_prompt,
    chat_fn: Callable[..., str] = chat_completion,
) -> dict[str, Any]:
    """Trace each pair, average per-layer deltas, persist, return the concept."""
    layers = middle_layers(layer_count)
    note = progress or (lambda message: None)

    sums: dict[int, list[float]] = {}
    pair_count = 0
    for pair in pairs:
        note(f"Tracing pair {pair['id'] + 1}/{len(pairs)}...")
        pos = _final_token_vectors(trace_fn(base_url, pair["positive_prompt"], model_alias=model_alias, layers=layers, include_vectors=True))
        neg = _final_token_vectors(trace_fn(base_url, pair["negative_prompt"], model_alias=model_alias, layers=layers, include_vectors=True))
        shared = sorted(set(pos) & set(neg))
        if not shared:
            raise RuntimeError(f"Pair {pair['id']}: trace returned no shared layers with vectors.")
        for layer in shared:
            width = min(len(pos[layer]), len(neg[layer]))
            delta = [float(pos[layer][i]) - float(neg[layer][i]) for i in range(width)]
            if layer in sums:
                existing = sums[layer]
                sums[layer] = [existing[i] + delta[i] for i in range(min(len(existing), width))]
            else:
                sums[layer] = delta
        pair_count += 1

    vectors = {layer: [value / pair_count for value in values] for layer, values in sums.items()}
    norms = {layer: sum(v * v for v in values) ** 0.5 for layer, values in vectors.items()}
    mean_norm = sum(norms.values()) / len(norms) if norms else 0.0
    hidden_size = max((len(values) for values in vectors.values()), default=0)

    note("Sampling the first positive prompt's actual response...")
    try:
        sample_response = chat_fn(base_url, pairs[0]["positive_prompt"], max_new_tokens=max_new_tokens, temperature=0.0, model_alias=model_alias)
    except Exception as exc:
        sample_response = f"(response unavailable: {exc})"

    concept = {
        "id": f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{_slug(label)}",
        "name": str(label or "concept"),
        "model": model_label,
        "created_at": _now_iso(),
        "prompt_pairs": pairs,
        "sample_response": sample_response,
        "concept_vectors": {str(layer): values for layer, values in vectors.items()},
        "summary_stats": {
            "pair_count": pair_count,
            "layers": sorted(vectors),
            "layer_count": len(vectors),
            "hidden_size": hidden_size,
            "mean_norm": mean_norm,
            "norms": {str(layer): norms[layer] for layer in norms},
            "token_strategy": "final_prompt_token",
            "layer_strategy": "middle_40_to_70_percent",
        },
    }
    save_concept(concept)
    return concept


def save_concept(concept: dict[str, Any]) -> Path:
    CONCEPT_DIR.mkdir(parents=True, exist_ok=True)
    path = CONCEPT_DIR / f"{concept['id']}.json"
    path.write_text(json.dumps(concept), encoding="utf-8")
    return path


def list_concepts() -> list[dict[str, Any]]:
    """Newest first; vectors stay on disk until needed."""
    CONCEPT_DIR.mkdir(parents=True, exist_ok=True)
    summaries = []
    for path in sorted(CONCEPT_DIR.glob("*.json"), reverse=True):
        try:
            concept = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        summaries.append({
            "id": concept.get("id") or path.stem,
            "name": concept.get("name", path.stem),
            "model": concept.get("model", ""),
            "created_at": concept.get("created_at", ""),
            "summary_stats": concept.get("summary_stats", {}),
            "path": str(path),
        })
    return summaries


def load_concept(concept_id: str) -> dict[str, Any]:
    path = CONCEPT_DIR / f"{concept_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def steering_payload_from_concept(
    concept: dict[str, Any],
    mode: str,
    token_scope: str = "generated",
    strength_multiplier: float = 1.0,
    top_dims: int = TOP_DIMS_PER_LAYER,
) -> dict[str, Any]:
    """Top-K dims per layer of the averaged delta as per-target-delta steering."""
    multiplier = STEERING_MODES[mode] * BASE_APPLY_SCALE * float(strength_multiplier)
    targets = []
    covered = 0.0
    total = 0.0
    for layer_text, values in (concept.get("concept_vectors") or {}).items():
        layer = int(layer_text)
        ranked = sorted(range(len(values)), key=lambda i: -abs(values[i]))[: max(1, top_dims)]
        total += sum(v * v for v in values)
        covered += sum(values[i] * values[i] for i in ranked)
        for dim in ranked:
            targets.append({
                "node_id": f"L{layer}-N{dim}",
                "layer": layer,
                "node": dim,
                "node_range": [dim, dim],
                "delta": float(values[dim]) * multiplier,
            })
    if not targets:
        raise ValueError("Concept has no vectors to apply.")
    return {
        "payload": {
            "enabled": True,
            "targets": targets,
            "direction": "toward",
            "strength": 1.0,  # fallback only; every target carries its own delta
            "token_scope": token_scope,
        },
        "target_count": len(targets),
        "norm_coverage": (covered / total) ** 0.5 if total > 0 else 0.0,
    }


def _degradation_flags(text: str) -> list[str]:
    flags = []
    stripped = str(text or "").strip()
    if not stripped:
        return ["empty output"]
    words = stripped.split()
    if len(words) >= 6:
        top = max(words.count(word) for word in set(words))
        if top / len(words) > 0.4:
            flags.append("heavy repetition")
    printable = sum(1 for ch in stripped if ch.isascii() and (ch.isprintable() or ch.isspace()))
    if printable / len(stripped) < 0.7:
        flags.append("garbled characters")
    wordlike = sum(1 for ch in stripped if ch.isalnum() or ch.isspace())
    if wordlike / len(stripped) < 0.65:
        flags.append("symbol soup")
    return flags


def _diff_summary(baseline: str, steered: str) -> dict[str, Any]:
    ratio = difflib.SequenceMatcher(None, str(baseline or ""), str(steered or "")).ratio()
    change = 1.0 - ratio
    if change < 0.02:
        verdict = "identical"
    elif change < 0.25:
        verdict = "minor change"
    elif change < 0.6:
        verdict = "moderate change"
    else:
        verdict = "heavy change"
    return {
        "change_score": change,
        "verdict": verdict,
        "degradation": _degradation_flags(steered),
    }


def baseline_responses(
    base_url: str,
    prompts: list[str],
    model_alias: str | None = None,
    max_new_tokens: int = 96,
    progress: Callable[[str], None] | None = None,
    chat_fn: Callable[..., str] = chat_completion,
) -> dict[str, str]:
    """Unsteered responses per prompt (temperature 0 so steering runs can
    reuse them as the comparison baseline)."""
    note = progress or (lambda message: None)
    responses: dict[str, str] = {}
    for index, prompt in enumerate(prompts):
        note(f"Baseline {index + 1}/{len(prompts)}...")
        responses[prompt] = chat_fn(base_url, prompt, max_new_tokens=max_new_tokens, temperature=0.0, model_alias=model_alias)
    return responses


def run_steering(
    base_url: str,
    concept: dict[str, Any],
    prompts: list[str],
    mode: str,
    token_scope: str = "generated",
    strength_multiplier: float = 1.0,
    model_alias: str | None = None,
    max_new_tokens: int = 96,
    progress: Callable[[str], None] | None = None,
    chat_fn: Callable[..., str] = chat_completion,
    baselines: dict[str, str] | None = None,
) -> dict[str, Any]:
    note = progress or (lambda message: None)
    plan = steering_payload_from_concept(concept, mode, token_scope=token_scope, strength_multiplier=strength_multiplier)
    baselines = baselines or {}

    results = []
    for index, prompt in enumerate(prompts):
        if prompt in baselines and str(baselines[prompt]).strip():
            baseline = baselines[prompt]
        else:
            note(f"Prompt {index + 1}/{len(prompts)}: baseline...")
            baseline = chat_fn(base_url, prompt, max_new_tokens=max_new_tokens, temperature=0.0, model_alias=model_alias)
        note(f"Prompt {index + 1}/{len(prompts)}: steered...")
        steered = chat_fn(
            base_url, prompt, max_new_tokens=max_new_tokens, temperature=0.0, model_alias=model_alias,
            direct_activation_steering=plan["payload"], direct_activation_steering_supported=True,
        )
        results.append({
            "prompt": prompt,
            "baseline": baseline,
            "steered": steered,
            **_diff_summary(baseline, steered),
        })

    run = {
        "id": f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{_slug(concept.get('name', 'run'))}",
        "created_at": _now_iso(),
        "concept_id": concept.get("id", ""),
        "concept_label": concept.get("name", ""),
        "steering_mode": mode,
        "token_scope": token_scope,
        "strength_multiplier": float(strength_multiplier),
        "target_count": plan["target_count"],
        "norm_coverage": plan["norm_coverage"],
        "results": results,
    }
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / f"{run['id']}.json").write_text(json.dumps(run), encoding="utf-8")
    return run
