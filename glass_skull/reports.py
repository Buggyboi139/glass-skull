from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .experiment_store import EXPERIMENT_DIR, load_run_artifact


REPORT_FILENAME = "report.md"
METADATA_FALLBACK_MAX_BYTES = 5 * 1024 * 1024


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def report_path_for_artifact(artifact_path: str | Path) -> Path:
    source = Path(artifact_path)
    if source.is_dir():
        return source / REPORT_FILENAME
    return source.parent / REPORT_FILENAME


def _artifact_rows(artifact: dict[str, Any]) -> dict[str, Any]:
    prompts = artifact.get("prompts") if isinstance(artifact.get("prompts"), list) else []
    summary = artifact.get("summary") if isinstance(artifact.get("summary"), dict) else {}
    return {
        "run_id": artifact.get("run_id", ""),
        "mode": artifact.get("mode", ""),
        "backend": artifact.get("backend", ""),
        "model": artifact.get("model", ""),
        "created_at": artifact.get("created_at", ""),
        "prompt_count": summary.get("prompt_count", len(prompts)),
        "error_count": summary.get("error_count", 0),
        "trace_row_count": summary.get("trace_row_count", 0),
        "trace_unavailable_count": summary.get("trace_unavailable_count", 0),
        "trace_supported": summary.get("trace_supported", False),
    }


def _prompt_preview(prompt: dict[str, Any], index: int) -> str:
    text = str(prompt.get("prompt") or "").replace("\n", " ").strip()
    output = str(prompt.get("output") or "").replace("\n", " ").strip()
    label = str(prompt.get("label") or f"prompt-{index}")
    error = str(prompt.get("error") or "")
    parts = [f"- `{label}`"]
    if text:
        parts.append(f"prompt: {text[:180]}")
    if output:
        parts.append(f"output: {output[:180]}")
    if error:
        parts.append(f"error: {error[:180]}")
    return " | ".join(parts)


def _steering_lines(steering_payload: dict[str, Any] | None) -> list[str]:
    if not steering_payload:
        return ["- Direct steering: disabled or not used"]
    targets = steering_payload.get("targets") if isinstance(steering_payload.get("targets"), list) else []
    node_ids = [str(target.get("node_id") or "") for target in targets if isinstance(target, dict) and target.get("node_id")]
    return [
        f"- Direct steering: {'enabled' if steering_payload.get('enabled') else 'disabled'}",
        f"- Direction: {steering_payload.get('direction', '')}",
        f"- Signed strength: {steering_payload.get('strength', '')}",
        f"- Token scope: {steering_payload.get('token_scope', '')}",
        f"- Targets: {', '.join(node_ids) if node_ids else 'none'}",
    ]


def _first_patch(recipe: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(recipe, dict):
        return {}
    patches = recipe.get("patches")
    if isinstance(patches, list) and patches and isinstance(patches[0], dict):
        return patches[0]
    return recipe


def _activation_patch_lines(artifact: dict[str, Any], extra: dict[str, Any]) -> list[str]:
    recipe = extra.get("patch_recipe") if isinstance(extra.get("patch_recipe"), dict) else artifact.get("activation_patch")
    patch = _first_patch(recipe)
    summary = artifact.get("summary") if isinstance(artifact.get("summary"), dict) else {}
    if not patch and not recipe:
        return ["- Activation patch: disabled or not used"]
    return [
        f"- Patch mode: {patch.get('mode', '')}",
        f"- Layer: {patch.get('layer', '')}",
        f"- Token range: {patch.get('token_range', [recipe.get('token_start'), recipe.get('token_end')] if isinstance(recipe, dict) else '')}",
        f"- Node range: {patch.get('node_range', [recipe.get('node_start'), recipe.get('node_end')] if isinstance(recipe, dict) else '')}",
        f"- Strength: {patch.get('strength', recipe.get('strength', '') if isinstance(recipe, dict) else '')}",
        f"- Trace source: {summary.get('trace_source', '')}",
        f"- Data mode: {summary.get('data_mode', '')}",
        f"- Confidence: {summary.get('confidence', '')}",
    ]


def _patch_comparison_lines(extra: dict[str, Any]) -> list[str]:
    comparison = extra.get("patch_comparison")
    if not isinstance(comparison, dict):
        return ["- No patched-vs-baseline comparison recorded"]
    return [
        f"- Changed: {'yes' if comparison.get('changed') else 'no'}",
        f"- Length delta: {comparison.get('length_delta', '')}",
        f"- Baseline output: {comparison.get('baseline_output', '')}",
        f"- Patched output: {comparison.get('patched_output', '')}",
    ]


def render_run_report_markdown(
    artifact: dict[str, Any],
    *,
    steering_payload: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> str:
    rows = _artifact_rows(artifact)
    prompts = artifact.get("prompts") if isinstance(artifact.get("prompts"), list) else []
    extra = extra or {}
    lines = [
        "# Glass Skull Run Report",
        "",
        f"- Run ID: `{rows['run_id']}`",
        f"- Mode: {rows['mode']}",
        f"- Backend: {rows['backend']}",
        f"- Model: {rows['model']}",
        f"- Created: {rows['created_at']}",
        f"- Report written: {_now_iso()}",
        "",
        "## Trace",
        "",
        f"- Prompt count: {rows['prompt_count']}",
        f"- Error count: {rows['error_count']}",
        f"- Trace rows: {rows['trace_row_count']}",
        f"- Trace unavailable rows: {rows['trace_unavailable_count']}",
        f"- Trace supported: {'yes' if rows['trace_supported'] else 'no'}",
        f"- Trace provenance: {artifact.get('summary', {}).get('trace_provenance', 'not recorded') if isinstance(artifact.get('summary'), dict) else 'not recorded'}",
        "",
        "## Steering",
        "",
        *_steering_lines(steering_payload),
        "",
        "## Activation Patch",
        "",
        *_activation_patch_lines(artifact, extra),
        "",
        "## Patched vs Baseline",
        "",
        *_patch_comparison_lines(extra),
        "",
        "## Prompts",
        "",
    ]
    if prompts:
        lines.extend(_prompt_preview(prompt, index) for index, prompt in enumerate(prompts[:12]))
        if len(prompts) > 12:
            lines.append(f"- {len(prompts) - 12} additional prompt(s) omitted")
    else:
        lines.append("- No prompts recorded")
    if extra:
        lines.extend(["", "## Extra", "", "```json", json.dumps(extra, indent=2, sort_keys=True), "```"])
    return "\n".join(lines).rstrip() + "\n"


def write_run_report(
    experiment_dir: str | Path,
    artifact: dict[str, Any],
    *,
    steering_payload: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    target_dir = Path(experiment_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / REPORT_FILENAME
    path.write_text(
        render_run_report_markdown(artifact, steering_payload=steering_payload, extra=extra),
        encoding="utf-8",
    )
    return path


def latest_reports(limit: int = 25) -> list[dict[str, Any]]:
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for report_path in sorted(EXPERIMENT_DIR.glob(f"*/{REPORT_FILENAME}"), reverse=True):
        artifact_path = report_path.parent / "artifact.json"
        summary_path = report_path.parent / "summary.json"
        summary: dict[str, Any] = {}
        if summary_path.exists():
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except Exception:
                summary = {}
        if not summary and artifact_path.exists():
            try:
                if artifact_path.stat().st_size <= METADATA_FALLBACK_MAX_BYTES:
                    artifact = load_run_artifact(artifact_path)
                    summary = {
                        "run_id": artifact.get("run_id", ""),
                        "mode": artifact.get("mode", ""),
                        "backend": artifact.get("backend", ""),
                        "model": artifact.get("model", ""),
                        "created_at": artifact.get("created_at", ""),
                    }
            except Exception:
                summary = {}
        rows.append({
            "name": report_path.parent.name,
            "path": str(report_path),
            "artifact_path": str(artifact_path) if artifact_path.exists() else "",
            "run_id": summary.get("run_id", ""),
            "mode": summary.get("mode", ""),
            "backend": summary.get("backend") or summary.get("chat_backend") or "",
            "model": summary.get("model", ""),
            "created_at": summary.get("created_at", ""),
        })
        if len(rows) >= limit:
            break
    return rows
