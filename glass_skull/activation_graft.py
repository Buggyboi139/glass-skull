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
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .config import DATA_DIR
from .llama_client import EmptyReply, apply_chat_template, chat_completion, trace_glass_prompt

GRAFT_DIR = DATA_DIR / "activation_graft"
CONCEPT_DIR = GRAFT_DIR / "concepts"
RUN_DIR = GRAFT_DIR / "runs"

# Legacy fixed dim cap. Payloads now keep dims per layer until the truncated
# vector carries NORM_COVERAGE_TARGET of the concept's norm — a fixed 64 dims
# covered only 59% on a 5376-wide model (cosine ~0.59 to the true direction),
# which degraded output without expressing the concept. The server's sparse
# steering path builds one bias vector per layer regardless of target count,
# so a larger payload costs nothing at inference time.
TOP_DIMS_PER_LAYER = 64
NORM_COVERAGE_TARGET = 0.95

# Strength is sized relative to the model's own resid_pre magnitude, measured
# at build time (mean norm of the positive prompts' final-token vectors across
# the concept layers). Live-calibrated on gemma-4 31B (resid ~250 at layers
# 24-42): applying each layer's delta at ~6% of the resident norm (~15) gives
# a clean tone shift at full coherence; ~9% starts looping, ~11% degrades.
# This fraction transfers across models because it scales with what the model
# actually carries in the stream; a fixed absolute norm does not.
RESID_APPLY_FRACTION = 0.06
# Fallback for concepts saved before resid norms were recorded: fixed mean
# per-layer apply norm (original gemma-4 26B calibration).
TARGET_APPLY_NORM = 34.0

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
    "prompt": "Prompt only",
    "generated": "Generation only",
    "all": "Prompt + generation",
}

# The coherent-steering window varies by model (26B tolerated the full apply
# norm; a 31B broke down at it). The Autotune button probes the first prompt
# and steps the multiplier down until output stops degrading; manual strength
# is the primary driver and is never adjusted unless auto_tune is requested.
AUTO_TUNE_FACTOR = 0.6
AUTO_TUNE_MAX_STEPS = 3


def _looks_degraded(baseline: str, steered: str) -> bool:
    summary = _diff_summary(baseline, steered)
    return bool(summary["degradation"]) or summary["change_score"] > 0.9


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_run_id(label: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    return f"{stamp}_{uuid.uuid4().hex[:8]}_{_slug(label)}"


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
    token_scope: str = "generated",
    progress: Callable[[str], None] | None = None,
    max_new_tokens: int = 64,
    trace_fn: Callable[..., dict[str, Any]] = trace_glass_prompt,
    chat_fn: Callable[..., str] = chat_completion,
    template_fn: Callable[..., str] | None = apply_chat_template,
) -> dict[str, Any]:
    """Trace each pair, average per-layer deltas, persist, return the concept.
    token_scope is stored on the concept and used automatically at run time.

    Pairs are rendered through the server's chat template before tracing so
    the sampled activations come from the same distribution generation runs
    in (system prompt + template tokens, delta at the position where the
    model starts writing). Raw untemplated text is a fallback only."""
    layers = middle_layers(layer_count)
    note = progress or (lambda message: None)

    def _trace_text(prompt: str) -> str:
        if template_fn is None:
            return prompt
        rendered = template_fn(base_url, prompt, model_alias=model_alias)
        return rendered or prompt

    sums: dict[int, list[float]] = {}
    resid_norm_sums: dict[int, float] = {}
    pair_count = 0
    template_aligned = True
    seen_pairs: set[tuple[str, str]] = set()
    for pair in pairs:
        note(f"Tracing pair {pair['id'] + 1}/{len(pairs)}...")
        seen_pairs.add((pair["positive_prompt"], pair["negative_prompt"]))
        pos_text = _trace_text(pair["positive_prompt"])
        neg_text = _trace_text(pair["negative_prompt"])
        if pos_text == pair["positive_prompt"] or neg_text == pair["negative_prompt"]:
            template_aligned = False
        pos = _final_token_vectors(trace_fn(base_url, pos_text, model_alias=model_alias, layers=layers, include_vectors=True))
        neg = _final_token_vectors(trace_fn(base_url, neg_text, model_alias=model_alias, layers=layers, include_vectors=True))
        shared = sorted(set(pos) & set(neg))
        if not shared:
            raise RuntimeError(f"Pair {pair['id']}: trace returned no shared layers with vectors.")
        for layer in shared:
            width = min(len(pos[layer]), len(neg[layer]))
            delta = [float(pos[layer][i]) - float(neg[layer][i]) for i in range(width)]
            resid_norm_sums[layer] = resid_norm_sums.get(layer, 0.0) + sum(float(v) * float(v) for v in pos[layer]) ** 0.5
            if layer in sums:
                existing = sums[layer]
                sums[layer] = [existing[i] + delta[i] for i in range(min(len(existing), width))]
            else:
                sums[layer] = delta
        pair_count += 1
    if not template_aligned:
        note("Chat template unavailable; traced raw prompts instead (weaker transfer to steered runs).")
    if len(seen_pairs) < pair_count:
        note(f"Note: only {len(seen_pairs)} distinct pair(s) — duplicates average to a single sample and add nothing.")

    vectors = {layer: [value / pair_count for value in values] for layer, values in sums.items()}
    norms = {layer: sum(v * v for v in values) ** 0.5 for layer, values in vectors.items()}
    mean_norm = sum(norms.values()) / len(norms) if norms else 0.0
    resid_norms = {layer: total / pair_count for layer, total in resid_norm_sums.items()}
    mean_resid_norm = sum(resid_norms.values()) / len(resid_norms) if resid_norms else 0.0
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
        "token_scope": token_scope if token_scope in SCOPE_LABELS else "generated",
        "sample_response": sample_response,
        "concept_vectors": {str(layer): values for layer, values in vectors.items()},
        "summary_stats": {
            "pair_count": pair_count,
            "distinct_pair_count": len(seen_pairs),
            "layers": sorted(vectors),
            "layer_count": len(vectors),
            "hidden_size": hidden_size,
            "mean_norm": mean_norm,
            "norms": {str(layer): norms[layer] for layer in norms},
            # typical resid_pre magnitude of this model at these layers, for
            # sizing the applied delta relative to the resident signal
            "mean_resid_norm": mean_resid_norm,
            "resid_norms": {str(layer): resid_norms[layer] for layer in resid_norms},
            "template_aligned": template_aligned,
            "token_strategy": "final_prompt_token_templated" if template_aligned else "final_prompt_token",
            "layer_strategy": "middle_40_to_70_percent",
        },
    }
    save_concept(concept)
    # new build dumps previous unpinned concepts so stale ones cannot be
    # picked by accident (pin a concept to keep it across builds)
    prune_concepts({concept["id"]})
    return concept


GRAFT_PINS_PATH = GRAFT_DIR / "pins.json"


def load_pinned_concepts() -> set[str]:
    try:
        payload = json.loads(GRAFT_PINS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    return {str(item) for item in payload} if isinstance(payload, list) else set()


def _write_pins(pins: set[str]) -> None:
    GRAFT_PINS_PATH.parent.mkdir(parents=True, exist_ok=True)
    GRAFT_PINS_PATH.write_text(json.dumps(sorted(pins)), encoding="utf-8")


def toggle_pinned_concept(concept_id: str) -> bool:
    pins = load_pinned_concepts()
    pinned = str(concept_id) not in pins
    if pinned:
        pins.add(str(concept_id))
    else:
        pins.discard(str(concept_id))
    _write_pins(pins)
    return pinned


def keep_pinned_concept(concept_id: str) -> bool:
    concept_id = str(concept_id or "").strip()
    if not concept_id:
        return False
    pins = load_pinned_concepts()
    if concept_id in pins:
        return False
    pins.add(concept_id)
    _write_pins(pins)
    return True


def saved_run_concept_ids() -> set[str]:
    """Concept ids referenced by at least one saved steering run."""
    return {str(item.get("concept_id") or "") for item in list_saved_runs()} - {""}


def release_concept(concept_id: str) -> dict[str, Any]:
    """Globally release a concept: unsave every pin that references it, then
    drop its keep. Saved pins and kept concepts are one unit — releasing the
    concept must not leave pins pointing at a soon-to-be-pruned concept."""
    concept_id = str(concept_id or "").strip()
    unsaved_run_ids: list[str] = []
    if concept_id:
        for item in list_saved_runs():
            if str(item.get("concept_id") or "") != concept_id:
                continue
            run = load_run(str(item["id"]))
            run["saved"] = False
            run["updated_at"] = _now_iso()
            save_run(run)
            unsaved_run_ids.append(str(item["id"]))
        pins = load_pinned_concepts()
        if concept_id in pins:
            pins.discard(concept_id)
            _write_pins(pins)
    return {"concept_id": concept_id, "unsaved_run_ids": unsaved_run_ids}


def prune_concepts(keep_ids: set[str]) -> list[str]:
    """Dump previous concepts except keep_ids (the newest), kept ones, and
    concepts still referenced by a saved run — a saved pin must never outlive
    its concept, even if the pins file is out of sync."""
    CONCEPT_DIR.mkdir(parents=True, exist_ok=True)
    keep = set(keep_ids) | load_pinned_concepts() | saved_run_concept_ids()
    deleted = []
    for path in CONCEPT_DIR.glob("*.json"):
        if path.stem not in keep:
            path.unlink(missing_ok=True)
            deleted.append(path.stem)
    return deleted


def prune_runs(keep_ids: set[str]) -> list[str]:
    """Dump previous unsaved steering-run records except keep_ids."""
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    keep = set(keep_ids)
    deleted = []
    for path in RUN_DIR.glob("*.json"):
        try:
            run = load_run(path.stem)
        except (OSError, json.JSONDecodeError, ValueError):
            continue
        if path.stem not in keep and not run.get("saved"):
            path.unlink(missing_ok=True)
            deleted.append(path.stem)
    return deleted


def _run_with_metadata_defaults(run: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(run)
    created_at = str(normalized.get("created_at") or "")
    normalized["saved"] = bool(normalized.get("saved", False))
    normalized["title"] = str(normalized.get("title") or "")
    normalized["notes"] = str(normalized.get("notes") or "")
    normalized["updated_at"] = str(normalized.get("updated_at") or created_at)
    return normalized


def save_run(run: dict[str, Any]) -> Path:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    normalized = _run_with_metadata_defaults(run)
    run_id = str(normalized.get("id") or "").strip()
    if not run_id:
        raise ValueError("Run is missing an id.")
    path = RUN_DIR / f"{run_id}.json"
    path.write_text(json.dumps(normalized), encoding="utf-8")
    return path


def load_run(run_id: str) -> dict[str, Any]:
    path = RUN_DIR / f"{run_id}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Run {run_id} is not a JSON object.")
    payload.setdefault("id", path.stem)
    return _run_with_metadata_defaults(payload)


def list_saved_runs() -> list[dict[str, Any]]:
    """Saved run summaries, newest update first."""
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    summaries = []
    for path in RUN_DIR.glob("*.json"):
        try:
            run = load_run(path.stem)
        except (OSError, json.JSONDecodeError, ValueError):
            continue
        if not run.get("saved"):
            continue
        results = run.get("results") if isinstance(run.get("results"), list) else []
        summaries.append({
            "id": run.get("id") or path.stem,
            "title": run.get("title", ""),
            "notes": run.get("notes", ""),
            "created_at": run.get("created_at", ""),
            "updated_at": run.get("updated_at", ""),
            "concept_id": run.get("concept_id", ""),
            "concept_label": run.get("concept_label", ""),
            "steering_mode": run.get("steering_mode", ""),
            "token_scope": run.get("token_scope", ""),
            "strength_multiplier": run.get("strength_multiplier", 1.0),
            "target_count": run.get("target_count", 0),
            "norm_coverage": run.get("norm_coverage", 0.0),
            "prompt_count": len(results),
            "path": str(path),
        })
    return sorted(summaries, key=lambda item: (item.get("updated_at") or item.get("created_at") or "", item.get("id") or ""), reverse=True)


def latest_saved_run_for_concept(concept_id: str) -> dict[str, Any] | None:
    """Newest saved pin referencing the concept, so callers outside the graft
    tab (e.g. chat) can reuse its tested mode/scope/strength instead of
    guessing defaults."""
    concept_id = str(concept_id or "").strip()
    if not concept_id:
        return None
    for item in list_saved_runs():
        if str(item.get("concept_id") or "") == concept_id:
            return item
    return None


def save_run_pin(run_id: str, title: str = "", notes: str = "") -> dict[str, Any]:
    run = load_run(run_id)
    run["saved"] = True
    run["title"] = str(title or "")
    run["notes"] = str(notes or "")
    run["updated_at"] = _now_iso()
    keep_pinned_concept(str(run.get("concept_id") or ""))
    save_run(run)
    return run


def unsave_run(run_id: str) -> dict[str, Any]:
    run = load_run(run_id)
    run["saved"] = False
    run["updated_at"] = _now_iso()
    save_run(run)
    # saved pins and kept concepts are one unit: unsaving the last pin for a
    # concept releases the concept's keep with it
    concept_id = str(run.get("concept_id") or "")
    if concept_id and concept_id not in saved_run_concept_ids():
        pins = load_pinned_concepts()
        if concept_id in pins:
            pins.discard(concept_id)
            _write_pins(pins)
            # transient marker for the UI; written after save_run on purpose
            run["released_concept_id"] = concept_id
    return run


def append_concept_benchmark(concept_id: str, note: dict[str, Any]) -> dict[str, Any]:
    """Append an auto-graded benchmark note to a concept and persist it.
    Notes accumulate on the concept file (`benchmark_results`) so grades
    survive across sessions and travel with the concept."""
    concept = load_concept(str(concept_id))
    notes = concept.get("benchmark_results")
    if not isinstance(notes, list):
        notes = []
    notes.append(dict(note))
    concept["benchmark_results"] = notes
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
    pins = load_pinned_concepts()
    summaries = []
    for path in sorted(CONCEPT_DIR.glob("*.json"), reverse=True):
        try:
            concept = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        concept_id = concept.get("id") or path.stem
        summaries.append({
            "id": concept_id,
            "name": concept.get("name", path.stem),
            "model": concept.get("model", ""),
            "created_at": concept.get("created_at", ""),
            "summary_stats": concept.get("summary_stats", {}),
            # concepts saved before scope-at-build default to the known-good mode
            "token_scope": concept.get("token_scope") or "all",
            "benchmark_results": concept.get("benchmark_results") if isinstance(concept.get("benchmark_results"), list) else [],
            "pinned": concept_id in pins,
            "path": str(path),
        })
    return summaries


def load_concept(concept_id: str) -> dict[str, Any]:
    path = CONCEPT_DIR / f"{concept_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def steering_payload_from_concept(
    concept: dict[str, Any],
    mode: str,
    token_scope: str = "all",
    strength_multiplier: float = 1.0,
    top_dims: int | None = None,
) -> dict[str, Any]:
    """Per-layer delta dims as per-target-delta steering. By default each
    layer keeps its strongest dims until the truncated vector carries
    NORM_COVERAGE_TARGET of the layer's norm (direction stays faithful on any
    hidden size); pass top_dims for a fixed per-layer cap instead.

    Strength: concepts carrying build-time resid norms are applied at
    RESID_APPLY_FRACTION of the model's own resid_pre magnitude, each layer
    normalized to the same apply norm (the live-validated configuration).
    Legacy concepts fall back to the fixed TARGET_APPLY_NORM mean scale."""
    vectors = concept.get("concept_vectors") or {}
    norms_by_layer = {key: sum(v * v for v in values) ** 0.5 for key, values in vectors.items()}
    norms = list(norms_by_layer.values())
    mean_norm = sum(norms) / len(norms) if norms else 0.0
    mean_resid_norm = float((concept.get("summary_stats") or {}).get("mean_resid_norm") or 0.0)
    mode_strength = STEERING_MODES[mode] * float(strength_multiplier)
    apply_norm = RESID_APPLY_FRACTION * mean_resid_norm if mean_resid_norm > 0 else 0.0
    legacy_scale = (TARGET_APPLY_NORM / mean_norm) if mean_norm > 0 else 1.0
    targets = []
    covered = 0.0
    total = 0.0
    for layer_text, values in vectors.items():
        layer = int(layer_text)
        layer_norm = norms_by_layer[layer_text]
        if apply_norm > 0 and layer_norm > 0:
            multiplier = mode_strength * apply_norm / layer_norm
        else:
            multiplier = mode_strength * legacy_scale
        ranked_all = sorted(range(len(values)), key=lambda i: -abs(values[i]))
        layer_total = sum(v * v for v in values)
        if top_dims is not None:
            ranked = ranked_all[: max(1, top_dims)]
        else:
            ranked = []
            layer_covered = 0.0
            for dim in ranked_all:
                ranked.append(dim)
                layer_covered += values[dim] * values[dim]
                if layer_total > 0 and layer_covered / layer_total >= NORM_COVERAGE_TARGET ** 2:
                    break
        total += layer_total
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


def run_steering(
    base_url: str,
    concept: dict[str, Any],
    prompts: list[str],
    mode: str,
    token_scope: str = "all",
    strength_multiplier: float = 1.0,
    model_alias: str | None = None,
    max_new_tokens: int = 96,
    progress: Callable[[str], None] | None = None,
    chat_fn: Callable[..., str] = chat_completion,
    auto_tune: bool = False,
) -> dict[str, Any]:
    note = progress or (lambda message: None)

    def reply(prompt: str, **steering: Any) -> str:
        try:
            return chat_fn(base_url, prompt, max_new_tokens=max_new_tokens, temperature=0.0, model_alias=model_alias, **steering)
        except EmptyReply:
            # what too strong a graft can do: a result to show and to step
            # down from, like any other degraded reply
            return ""

    requested_multiplier = float(strength_multiplier)
    effective_multiplier = requested_multiplier
    plan = steering_payload_from_concept(concept, mode, token_scope=token_scope, strength_multiplier=effective_multiplier)

    results = []
    for index, prompt in enumerate(prompts):
        note(f"Prompt {index + 1}/{len(prompts)}: baseline...")
        baseline = reply(prompt)
        note(f"Prompt {index + 1}/{len(prompts)}: steered...")
        steered = reply(prompt, direct_activation_steering=plan["payload"], direct_activation_steering_supported=True)
        if index == 0 and auto_tune and baseline:
            # probe: if the first steered output broke down, step the strength
            # into the coherent window instead of returning gibberish
            for _attempt in range(AUTO_TUNE_MAX_STEPS):
                if not _looks_degraded(baseline, steered):
                    break
                effective_multiplier *= AUTO_TUNE_FACTOR
                note(f"Output degraded; auto-tuning strength down to x{effective_multiplier:.2f}...")
                plan = steering_payload_from_concept(concept, mode, token_scope=token_scope, strength_multiplier=effective_multiplier)
                steered = reply(prompt, direct_activation_steering=plan["payload"], direct_activation_steering_supported=True)
        results.append({
            "prompt": prompt,
            "baseline": baseline,
            "steered": steered,
            **_diff_summary(baseline, steered),
        })

    created_at = _now_iso()
    run = {
        "id": _new_run_id(concept.get("name", "run")),
        "created_at": created_at,
        "saved": False,
        "title": "",
        "notes": "",
        "updated_at": created_at,
        "concept_id": concept.get("id", ""),
        "concept_label": concept.get("name", ""),
        "steering_mode": mode,
        "token_scope": token_scope,
        "strength_multiplier": effective_multiplier,
        "requested_multiplier": requested_multiplier,
        "auto_tuned": effective_multiplier != requested_multiplier,
        "target_count": plan["target_count"],
        "norm_coverage": plan["norm_coverage"],
        "results": results,
    }
    save_run(run)
    prune_runs({run["id"]})
    return run
