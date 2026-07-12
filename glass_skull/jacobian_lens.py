"""Jacobian Lens: per-layer transport matrices read through the model head.

A lens maps a resid_pre residual at layer l into the final-residual basis
(h_hat = J_l @ h + b_l); the model's own final norm + head then turn h_hat
into token logits — "what is the model saying at this layer/position". The
patched llama.cpp server owns the heavy parts (lens GGUF attach, readout,
fit-statistic accumulation, project-out steering); this module owns the lens
file store, the ridge solve, corpus handling, heatmap shaping, and steering
payload construction.

Lens files are byte-compatible with jlens-gguf
(github.com/igorbarshteyn/jlens-gguf): arch "jlens", tensors
`jlens.J.{layer}` [d, d] F16 (h_hat = J @ h) and optional `jlens.b.{layer}`
[d] F32, plus the jlens metadata keys — their `inspect` / `convert-pt`
tooling works on our files. Sources are OUR resid_pre coordinates (what the
map and steering already use); the fit target is the pseudo-layer `n_layer`
(the residual entering the final norm), recorded in `jlens.target_layer`.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .activation_graft import NORM_COVERAGE_TARGET, RESID_APPLY_FRACTION, TARGET_APPLY_NORM
from .config import DATA_DIR
from .llama_client import (
    lens_fit_abort,
    lens_fit_accumulate,
    lens_fit_begin,
    lens_fit_finalize,
    lens_fit_matrix,
    steering_project_out_supported,
)

JLENS_DIR = DATA_DIR / "jlens"
LENS_DIR = JLENS_DIR / "lenses"
CORPUS_DIR = JLENS_DIR / "corpus"

LENS_FORMAT_VERSION = 1
# jlens fit defaults (fitting.py): leading attention-sink positions and the
# final position are excluded from the average; prompts truncate at 128 tokens.
SKIP_FIRST_POSITIONS = 16
MAX_FIT_POSITIONS = 128
DEFAULT_RIDGE = 1e-4
MIN_CORPUS_CHARS = 400


def ensure_jlens_dirs() -> None:
    for path in (JLENS_DIR, LENS_DIR, CORPUS_DIR):
        path.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------
# lens store
# --------------------------------------------------------------------------


def model_lens_fingerprint(model_path: str, embedding_width: int) -> str:
    """Directory key for a model's lenses: file basename + residual width.

    Robust to alias renames and router restarts; the width guard keeps a lens
    from ever being offered to a differently-shaped model with the same name.
    """
    stem = Path(str(model_path or "unknown")).stem
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem) or "unknown"
    return f"{stem}-d{int(embedding_width)}"


def lens_dir_for(fingerprint: str) -> Path:
    return LENS_DIR / fingerprint


def list_lenses(fingerprint: str) -> list[dict[str, Any]]:
    """Newest first; matrices stay on disk (manifest sidecars only)."""
    lens_dir = lens_dir_for(fingerprint)
    if not lens_dir.is_dir():
        return []
    entries = []
    for path in sorted(lens_dir.glob("*.gguf"), key=lambda p: p.stat().st_mtime, reverse=True):
        manifest_path = path.with_suffix(".json")
        manifest: dict[str, Any] = {}
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                manifest = {}
        entries.append({"name": path.stem, "path": str(path), "manifest": manifest})
    return entries


def save_lens_manifest(lens_path: str | Path, manifest: dict[str, Any]) -> Path:
    path = Path(lens_path).with_suffix(".json")
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# lens GGUF I/O (jlens-compatible)
# --------------------------------------------------------------------------


def write_lens_gguf(
    path: str | Path,
    jacobians: dict[int, np.ndarray],
    *,
    d_model: int,
    biases: dict[int, np.ndarray] | None = None,
    n_prompts: int = 0,
    target_layer: int = -1,
    fit_method: str = "regression",
    base_model: str = "",
    h_rms: dict[int, float] | None = None,
) -> Path:
    """Write a lens GGUF in the jlens-gguf schema (J matrices stored F16)."""
    import gguf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    source_layers = sorted(int(layer) for layer in jacobians)
    for layer in source_layers:
        matrix = np.asarray(jacobians[layer])
        if matrix.shape != (d_model, d_model):
            raise ValueError(f"J_{layer} has shape {matrix.shape}, expected {(d_model, d_model)}")

    writer = gguf.GGUFWriter(str(path), arch="jlens")
    writer.add_uint32("jlens.format_version", LENS_FORMAT_VERSION)
    writer.add_uint32("jlens.d_model", int(d_model))
    writer.add_uint32("jlens.n_prompts", int(n_prompts))
    writer.add_int32("jlens.target_layer", int(target_layer))
    writer.add_array("jlens.source_layers", source_layers)
    writer.add_string("jlens.fit_method", fit_method)
    if base_model:
        writer.add_string("jlens.base_model", base_model)
    if h_rms:
        writer.add_array("jlens.h_rms", [float(h_rms.get(layer, 0.0)) for layer in source_layers])
    biases = biases or {}
    for layer in source_layers:
        writer.add_tensor(f"jlens.J.{layer}", np.ascontiguousarray(jacobians[layer], dtype=np.float16))
        if layer in biases:
            writer.add_tensor(f"jlens.b.{layer}", np.ascontiguousarray(biases[layer], dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _gguf_kv(reader: Any, key: str, default: Any = None) -> Any:
    field = reader.fields.get(key)
    if field is None:
        return default
    try:
        return field.contents()
    except Exception:
        part = field.parts[field.data[0]]
        return part[0].item() if hasattr(part, "item") else part


def read_lens_gguf(path: str | Path) -> dict[str, Any]:
    """Load a lens written by write_lens_gguf (or by jlens-gguf itself)."""
    import gguf

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(str(path))
    reader = gguf.GGUFReader(str(path))
    arch = _gguf_kv(reader, "general.architecture")
    if arch != "jlens":
        raise ValueError(f"{path} is not a jlens GGUF (architecture={arch!r})")
    d_model = int(_gguf_kv(reader, "jlens.d_model"))
    source_layers = [int(layer) for layer in (_gguf_kv(reader, "jlens.source_layers", []) or [])]
    h_rms_values = [float(v) for v in (_gguf_kv(reader, "jlens.h_rms", []) or [])]
    jacobians: dict[int, np.ndarray] = {}
    biases: dict[int, np.ndarray] = {}
    for tensor in reader.tensors:
        name = tensor.name
        if name.startswith("jlens.J."):
            layer = int(name.split(".")[-1])
            jacobians[layer] = np.asarray(tensor.data, dtype=np.float32).reshape(d_model, d_model)
        elif name.startswith("jlens.b."):
            layer = int(name.split(".")[-1])
            biases[layer] = np.asarray(tensor.data, dtype=np.float32).reshape(d_model)
    return {
        "d_model": d_model,
        "n_prompts": int(_gguf_kv(reader, "jlens.n_prompts", 0)),
        "target_layer": int(_gguf_kv(reader, "jlens.target_layer", -1)),
        "fit_method": str(_gguf_kv(reader, "jlens.fit_method", "regression")),
        "base_model": str(_gguf_kv(reader, "jlens.base_model", "") or ""),
        "source_layers": source_layers or sorted(jacobians),
        "h_rms": {layer: value for layer, value in zip(source_layers, h_rms_values)},
        "jacobians": jacobians,
        "biases": biases,
    }


def write_identity_lens(path: str | Path, d_model: int, layers: list[int], base_model: str = "") -> Path:
    """The logit-lens baseline (J_l = I): the P1 correctness anchor."""
    eye = np.eye(int(d_model), dtype=np.float32)
    return write_lens_gguf(
        path,
        {int(layer): eye for layer in layers},
        d_model=int(d_model),
        fit_method="identity",
        base_model=base_model,
    )


# --------------------------------------------------------------------------
# fitting
# --------------------------------------------------------------------------


def ridge_solve(
    gram: np.ndarray,
    cross: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    n_samples: int,
    *,
    ridge: float = DEFAULT_RIDGE,
    affine: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Solve A ~ argmin sum ||A h_l (+ b) - h_final||^2 + lam ||A||^2.

    Inputs are the raw accumulated statistics (gram = sum X^T X, cross =
    sum X^T Y, sx/sy = column sums); the solve itself always runs in f64.
    Matches jlens fit_regression: lam = ridge * trace(cxx) / d, centered
    covariances when affine, A = solve(cxx + lam I, cxy).T, b = my - A mx.
    """
    d = gram.shape[0]
    gram = gram.astype(np.float64, copy=False)
    cross = cross.astype(np.float64, copy=False)
    mx = np.asarray(sx, dtype=np.float64) / n_samples
    my = np.asarray(sy, dtype=np.float64) / n_samples
    if affine:
        cxx = gram - n_samples * np.outer(mx, mx)
        cxy = cross - n_samples * np.outer(mx, my)
    else:
        cxx, cxy = gram, cross
    lam = float(ridge) * (float(np.trace(cxx)) / d)
    a_t = np.linalg.solve(cxx + lam * np.eye(d), cxy)
    matrix = a_t.T
    bias = (my - matrix @ mx) if affine else None
    return matrix.astype(np.float32), None if bias is None else bias.astype(np.float32)


def default_fit_layers(n_layer: int, stride: int = 3) -> list[int]:
    """Strided resid_pre source layers; the target (pseudo-layer n_layer) is
    added server-side and is never a source."""
    stride = max(1, int(stride))
    return sorted(set(range(0, int(n_layer), stride)))


def load_corpus_file(path: str | Path, n_prompts: int = 100, min_chars: int = MIN_CORPUS_CHARS) -> list[str]:
    """Blank-line-separated blocks of at least min_chars become prompts
    (jlens load_corpus parity, minus the wikitext streaming)."""
    text = Path(path).read_text(encoding="utf-8")
    blocks = [block.strip() for block in text.split("\n\n")]
    prompts = [block for block in blocks if len(block) >= min_chars]
    if not prompts:
        prompts = [text[i : i + 2000] for i in range(0, len(text), 2000)]
        prompts = [p for p in prompts if len(p) >= min_chars]
    return prompts[: max(1, int(n_prompts))]


def fit_lens(
    base_url: str,
    corpus_prompts: list[str],
    layers: list[int],
    *,
    out_path: str | Path,
    model_alias: str | None = None,
    ridge: float = DEFAULT_RIDGE,
    skip_first: int = SKIP_FIRST_POSITIONS,
    max_positions: int = MAX_FIT_POSITIONS,
    accum_dtype: str = "f32",
    base_model: str = "",
    corpus_label: str = "",
    progress: Callable[[str], None] | None = None,
    begin_fn: Callable[..., dict[str, Any]] = lens_fit_begin,
    accumulate_fn: Callable[..., dict[str, Any]] = lens_fit_accumulate,
    finalize_fn: Callable[..., dict[str, Any]] = lens_fit_finalize,
    matrix_fn: Callable[..., np.ndarray] = lens_fit_matrix,
    abort_fn: Callable[..., Any] = lens_fit_abort,
) -> dict[str, Any]:
    """Fit a regression lens through the server's accumulation session.

    The server holds the per-layer Gram/Cross accumulators (the raw vector
    map never leaves the process); each layer's statistics come back once,
    are ridge-solved here in f64, and the lens GGUF + manifest are written
    to out_path. The session is aborted on any failure.
    """
    notify = progress or (lambda _message: None)
    if not corpus_prompts:
        raise ValueError("Fit corpus is empty.")
    layers = sorted({int(layer) for layer in layers})
    if not layers:
        raise ValueError("No source layers requested.")

    begun = begin_fn(
        base_url,
        layers=layers,
        skip_first=int(skip_first),
        max_positions=int(max_positions),
        accum_dtype=accum_dtype,
        model_alias=model_alias,
    )
    session_id = str(begun.get("session_id") or "")
    if not session_id:
        raise RuntimeError("Lens fit begin returned no session id.")
    notify(f"Fit session {session_id}: {len(layers)} layers, ~{begun.get('estimated_bytes', 0) / 2**30:.1f} GiB accumulators")

    try:
        n_used = 0
        for index, prompt in enumerate(corpus_prompts):
            result = accumulate_fn(base_url, session_id=session_id, prompt=prompt, model_alias=model_alias)
            used = int(result.get("n_positions_used") or 0)
            if used > 0:
                n_used += 1
            notify(f"Corpus {index + 1}/{len(corpus_prompts)}: {used} positions (total {result.get('n_samples_total', '?')})")

        summary = finalize_fn(base_url, session_id=session_id, model_alias=model_alias)
        n_samples = int(summary.get("n_samples") or 0)
        if n_samples <= 0:
            raise RuntimeError("No corpus prompts were long enough to fit on.")
        d_model = int(summary.get("d") or 0)
        sy = np.asarray(summary.get("sy") or [], dtype=np.float64)
        sx_by_layer = {int(k): np.asarray(v, dtype=np.float64) for k, v in (summary.get("sx") or {}).items()}
        h_rms_by_layer = {int(k): float(v) for k, v in (summary.get("h_rms") or {}).items()}

        jacobians: dict[int, np.ndarray] = {}
        biases: dict[int, np.ndarray] = {}
        for index, layer in enumerate(layers):
            notify(f"Solving layer {layer} ({index + 1}/{len(layers)})...")
            gram = matrix_fn(base_url, session_id=session_id, layer=layer, kind="gram", model_alias=model_alias)
            cross = matrix_fn(base_url, session_id=session_id, layer=layer, kind="cross", model_alias=model_alias)
            matrix, bias = ridge_solve(gram, cross, sx_by_layer[layer], sy, n_samples, ridge=ridge)
            jacobians[layer] = matrix
            if bias is not None:
                biases[layer] = bias
    except BaseException:
        try:
            abort_fn(base_url, session_id=session_id, model_alias=model_alias)
        except Exception:
            pass
        raise

    abort_fn(base_url, session_id=session_id, model_alias=model_alias)
    target_layer = int(summary.get("target_layer") or -1)
    out = write_lens_gguf(
        out_path,
        jacobians,
        d_model=d_model,
        biases=biases,
        n_prompts=n_used,
        target_layer=target_layer,
        fit_method="regression",
        base_model=base_model,
        h_rms=h_rms_by_layer,
    )
    manifest = {
        "model": base_model,
        "d_model": d_model,
        "layers": layers,
        "target_layer": target_layer,
        "ridge": float(ridge),
        "skip_first": int(skip_first),
        "max_positions": int(max_positions),
        "accum_dtype": accum_dtype,
        "corpus": corpus_label,
        "n_prompts": n_used,
        "n_samples": n_samples,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    save_lens_manifest(out, manifest)
    return {"path": str(out), "manifest": manifest}


# --------------------------------------------------------------------------
# heatmap shaping
# --------------------------------------------------------------------------


def heatmap_frame(trace_payload: dict[str, Any]) -> dict[str, Any]:
    """Shape a lens-annotated trace response for a Plotly heatmap.

    Consumes `layer_inputs` rows carrying `lens.top_tokens`; returns parallel
    grids indexed [layer][position]: z (top-1 prob), top1 (piece), hover
    (multi-line top-k text), plus axis vectors `layers`, `positions`,
    `pieces` (prompt token text per position when the server included it).
    """
    rows = trace_payload.get("layer_inputs") or []
    cells: dict[tuple[int, int], list[dict[str, Any]]] = {}
    piece_by_position: dict[int, str] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        lens = row.get("lens")
        if not isinstance(lens, dict):
            continue
        top_tokens = lens.get("top_tokens")
        if not isinstance(top_tokens, list) or not top_tokens:
            continue
        layer = int(row.get("layer", -1))
        position = int(row.get("token_index", -1))
        if layer < 0 or position < 0:
            continue
        cells[(layer, position)] = top_tokens
        piece = row.get("piece")
        if isinstance(piece, str) and piece:
            piece_by_position[position] = piece

    layers = sorted({layer for layer, _ in cells})
    positions = sorted({position for _, position in cells})
    z: list[list[float | None]] = []
    top1: list[list[str]] = []
    hover: list[list[str]] = []
    for layer in layers:
        z_row: list[float | None] = []
        top1_row: list[str] = []
        hover_row: list[str] = []
        for position in positions:
            top_tokens = cells.get((layer, position))
            if not top_tokens:
                z_row.append(None)
                top1_row.append("")
                hover_row.append("")
                continue
            first = top_tokens[0]
            z_row.append(float(first.get("prob") or 0.0))
            top1_row.append(str(first.get("piece") or first.get("id") or ""))
            hover_row.append("<br>".join(
                f"{entry.get('piece') or entry.get('id')}  p={float(entry.get('prob') or 0.0):.3f}"
                for entry in top_tokens
            ))
        z.append(z_row)
        top1.append(top1_row)
        hover.append(hover_row)
    return {
        "layers": layers,
        "positions": positions,
        "pieces": [piece_by_position.get(position, str(position)) for position in positions],
        "z": z,
        "top1": top1,
        "hover": hover,
    }


# --------------------------------------------------------------------------
# interventions
# --------------------------------------------------------------------------


def steer_targets_from_direction(
    layer: int,
    vector: list[float] | np.ndarray,
    *,
    strength: float = 1.0,
    resid_norm: float = 0.0,
    sign: float = 1.0,
) -> list[dict[str, Any]]:
    """Per-target-delta steering entries for a lens direction at one layer.

    Sizing follows the graft rules exactly: dims are kept until the truncated
    vector carries NORM_COVERAGE_TARGET of the direction's norm, and the
    applied norm is RESID_APPLY_FRACTION of the layer's measured resid_pre
    norm (TARGET_APPLY_NORM fallback when unknown), scaled by strength.
    """
    values = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(values))
    if norm <= 0:
        raise ValueError("Lens direction has zero norm.")
    apply_norm = RESID_APPLY_FRACTION * float(resid_norm) if resid_norm > 0 else TARGET_APPLY_NORM
    multiplier = float(sign) * float(strength) * apply_norm / norm
    ranked = np.argsort(-np.abs(values))
    total = float(values @ values)
    kept: list[int] = []
    covered = 0.0
    for dim in ranked:
        kept.append(int(dim))
        covered += float(values[dim] * values[dim])
        if total > 0 and covered / total >= NORM_COVERAGE_TARGET ** 2:
            break
    return [
        {
            "node_id": f"L{int(layer)}-N{dim}",
            "layer": int(layer),
            "node": dim,
            "node_range": [dim, dim],
            "delta": float(values[dim]) * multiplier,
        }
        for dim in kept
    ]


def project_out_entries(layers: list[int], vector: list[float] | np.ndarray) -> list[dict[str, Any]]:
    values = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(values))
    if norm <= 0:
        raise ValueError("Ablation direction has zero norm.")
    unit = (values / norm).astype(np.float32)
    return [{"layer": int(layer), "vector": [float(v) for v in unit]} for layer in sorted({int(l) for l in layers})]


def merge_interventions(
    interventions: list[dict[str, Any]],
    glass_info: dict[str, Any] | None,
    *,
    token_scope: str = "all",
) -> dict[str, Any] | None:
    """Combine active interventions into one direct-activation-steering payload.

    steer/suppress entries become per-target-delta targets; ablate entries
    become project_out vectors. Raises before sending project_out to a server
    that does not advertise it (never degrade silently). Returns None when
    there is nothing to apply.
    """
    targets: list[dict[str, Any]] = []
    projections: list[dict[str, Any]] = []
    for item in interventions or []:
        kind = str(item.get("kind") or "")
        vector = item.get("vector")
        if vector is None:
            raise ValueError(f"Intervention {item.get('piece') or item.get('token_id')} has no vector.")
        if kind in ("steer", "suppress"):
            targets.extend(steer_targets_from_direction(
                int(item["layer"]),
                vector,
                strength=float(item.get("strength") or 1.0),
                resid_norm=float(item.get("resid_norm") or 0.0),
                sign=1.0 if kind == "steer" else -1.0,
            ))
        elif kind == "ablate":
            layers = item.get("layers") or [item.get("layer")]
            projections.extend(project_out_entries([int(l) for l in layers], vector))
        else:
            raise ValueError(f"Unknown intervention kind: {kind!r}")
    if projections and not steering_project_out_supported(glass_info):
        raise RuntimeError(
            "This llama.cpp server does not support project-out steering; "
            "rebuild it via scripts/setup_llama_cpp_glass.py to enable ablation."
        )
    if not targets and not projections:
        return None
    payload: dict[str, Any] = {
        "enabled": True,
        "targets": targets,
        "direction": "toward",
        "strength": 1.0,
        "token_scope": token_scope,
    }
    if projections:
        payload["project_out"] = projections
    return payload
