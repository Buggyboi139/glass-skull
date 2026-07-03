from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .llama_client import trace_glass_prompt
from .run_artifacts import build_run_artifact, normalize_llama_trace
from .ui_local import new_run_id


TraceFn = Callable[..., dict[str, Any]]


@dataclass(frozen=True)
class TraceSpec:
    prompts: list[str]
    layers: list[int]
    stream: str = "resid_pre"
    include_vectors: bool = True
    top_k: int = 8
    labels: list[str] = field(default_factory=list)
    max_new_tokens: int | None = None

    def __init__(
        self,
        *,
        prompts: str | list[str],
        layers: list[int],
        stream: str = "resid_pre",
        include_vectors: bool = True,
        top_k: int = 8,
        labels: list[str] | None = None,
        max_new_tokens: int | None = None,
    ) -> None:
        clean_stream = str(stream or "").strip()
        if clean_stream != "resid_pre":
            raise ValueError("Surgical trace v1 only supports resid_pre.")
        clean_prompts = [prompts] if isinstance(prompts, str) else list(prompts)
        clean_prompts = [str(prompt) for prompt in clean_prompts]
        if not clean_prompts:
            raise ValueError("TraceSpec.prompts must contain at least one prompt.")
        clean_layers = [int(layer) for layer in layers]
        if not clean_layers:
            raise ValueError("TraceSpec.layers must contain at least one layer.")
        if any(layer < 0 for layer in clean_layers):
            raise ValueError("TraceSpec.layers must be nonnegative.")

        object.__setattr__(self, "prompts", clean_prompts)
        object.__setattr__(self, "layers", clean_layers)
        object.__setattr__(self, "stream", clean_stream)
        object.__setattr__(self, "include_vectors", True if include_vectors is None else bool(include_vectors))
        object.__setattr__(self, "top_k", int(top_k))
        object.__setattr__(self, "labels", list(labels or []))
        object.__setattr__(self, "max_new_tokens", max_new_tokens)


@dataclass(frozen=True)
class TraceResult:
    spec: TraceSpec
    artifact: dict[str, Any]
    rows: list[dict[str, Any]]
    payloads: list[dict[str, Any]]


@dataclass(frozen=True)
class InterventionRecipe:
    patches: list[dict[str, Any]]
    source_vectors: list[dict[str, Any]] = field(default_factory=list)


def run_surgical_trace(
    base_url: str,
    spec: TraceSpec,
    *,
    model_alias: str | None = None,
    run_id: str | None = None,
    timeout: float = 300.0,
    trace_fn: TraceFn = trace_glass_prompt,
) -> TraceResult:
    trace_run_id = run_id or new_run_id("surgical_trace")
    prompt_runs: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    payloads: list[dict[str, Any]] = []

    for prompt_id, prompt in enumerate(spec.prompts):
        label = spec.labels[prompt_id] if prompt_id < len(spec.labels) and spec.labels[prompt_id] else f"prompt-{prompt_id}"
        payload = trace_fn(
            base_url,
            prompt,
            model_alias=model_alias,
            layers=spec.layers,
            streams=[spec.stream],
            max_new_tokens=spec.max_new_tokens,
            top_k=spec.top_k,
            with_pieces=True,
            include_vectors=True,
            timeout=timeout,
        )
        payloads.append(payload)
        rows = normalize_llama_trace(payload, prompt_id=prompt_id, label=label, metadata={"run_id": trace_run_id})
        all_rows.extend(rows)
        prompt_runs.append({
            "prompt_id": prompt_id,
            "label": label,
            "prompt": prompt,
            "trace_rows": rows,
            "metadata": {
                "trace_source": "llama.cpp",
                "stream": spec.stream,
                "include_vectors": True,
                "top_k": spec.top_k,
                "layers": spec.layers,
            },
        })

    artifact = build_run_artifact(
        run_id=trace_run_id,
        mode="Surgical trace",
        backend="llama.cpp",
        model=model_alias or "",
        prompts=prompt_runs,
        summary={
            "trace_source": "llama.cpp",
            "stream": spec.stream,
            "include_vectors_requested": True,
            "top_k": spec.top_k,
            "layers": spec.layers,
        },
    )
    return TraceResult(spec=spec, artifact=artifact, rows=all_rows, payloads=payloads)
