from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, MutableMapping
from uuid import uuid4

from .experiment_store import load_run_artifact
from .prompt_loader import PromptItem


LOCAL_TABS = ["Run", "Map", "Steer", "Reports"]
MAP_BATCH_HISTORY_LIMIT = 24


def new_run_id(prefix: str = "run") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{stamp}_{uuid4().hex[:8]}"


def parse_pasted_payload(text: str) -> list[PromptItem]:
    prompts = [line.strip() for line in text.splitlines() if line.strip()]
    return [
        PromptItem(
            prompt_id=index,
            prompt=prompt,
            metadata={"source": "pasted_payload", "batch_index": index},
        )
        for index, prompt in enumerate(prompts)
    ]


def repeated_prompt_items(prompt: str, repeat_count: int) -> list[PromptItem]:
    prompt = prompt.strip()
    if not prompt or repeat_count <= 0:
        return []
    return [
        PromptItem(
            prompt_id=index,
            prompt=prompt,
            metadata={"source": "repeat_current_message", "repeat_index": index, "repeat_count": repeat_count},
        )
        for index in range(repeat_count)
    ]


def batch_items_from_inputs(
    *,
    pasted_payload: str = "",
    repeat_prompt: str = "",
    repeat_count: int = 1,
    uploaded_items: list[PromptItem] | None = None,
) -> list[PromptItem]:
    items: list[PromptItem] = []
    for item in parse_pasted_payload(pasted_payload):
        items.append(item)
    offset = len(items)
    for item in repeated_prompt_items(repeat_prompt, repeat_count):
        item.prompt_id = offset + len(items) - offset
        items.append(item)
    offset = len(items)
    for index, item in enumerate(uploaded_items or []):
        metadata = dict(item.metadata or {})
        metadata.setdefault("source", "uploaded_file")
        items.append(PromptItem(prompt_id=offset + index, prompt=item.prompt, label=item.label, metadata=metadata))
    return items


def dashboard_context(mode: str, run_id: str | None) -> dict[str, str]:
    return {
        "mode": mode,
        "run_id": run_id or "none",
    }


def _valid_map_batch_entries(state: MutableMapping[str, Any]) -> list[dict[str, Any]]:
    history = state.get("map_batch_history")
    if not isinstance(history, list):
        return []
    return [
        entry
        for entry in history
        if isinstance(entry, dict)
        and (isinstance(entry.get("artifact"), dict) or str(entry.get("artifact_path") or "").strip())
    ]


def _clamped_map_batch_index(state: MutableMapping[str, Any], total: int) -> int:
    if total <= 0:
        return -1
    try:
        index = int(state.get("map_batch_index", total - 1))
    except (TypeError, ValueError):
        index = total - 1
    return min(max(index, 0), total - 1)


def _artifact_run_id(artifact: dict[str, Any]) -> str:
    return str(artifact.get("run_id") or "").strip()


def append_map_batch_history(
    state: MutableMapping[str, Any],
    artifact: dict[str, Any],
    *,
    artifact_path: str = "",
    limit: int = MAP_BATCH_HISTORY_LIMIT,
) -> None:
    if not isinstance(artifact, dict) or not artifact:
        return
    run_id = _artifact_run_id(artifact)
    if not run_id:
        return

    history = _valid_map_batch_entries(state)
    history = [entry for entry in history if str(entry.get("run_id") or "") != run_id]
    entry: dict[str, Any] = {
        "run_id": run_id,
        "created_at": str(artifact.get("created_at") or ""),
        "artifact_path": str(artifact_path or "").strip(),
        "prompt_count": _prompt_count(artifact),
        "first_prompt": _first_prompt_excerpt(artifact, 400),
    }
    # Path-backed entries reload their snapshot from disk on navigation, so the
    # in-memory reference can be evicted; artifacts can run to hundreds of MB
    # and deep-copying 24 of them into session state starved the whole app.
    entry["artifact"] = artifact if entry["artifact_path"] else deepcopy(artifact)
    history.append(entry)
    if limit > 0:
        history = history[-limit:]
    state["map_batch_history"] = history
    state["map_batch_index"] = len(history) - 1
    _evict_inactive_map_batch_artifacts(history, len(history) - 1)


def _evict_inactive_map_batch_artifacts(history: list[dict[str, Any]], active_index: int) -> None:
    for index, entry in enumerate(history):
        if index != active_index and entry.get("artifact_path") and entry.get("artifact") is not None:
            entry["artifact"] = None


def _entry_artifact(entry: dict[str, Any]) -> dict[str, Any]:
    artifact = entry.get("artifact")
    if isinstance(artifact, dict) and artifact:
        return artifact
    path = str(entry.get("artifact_path") or "").strip()
    if not path:
        return {}
    try:
        loaded = load_run_artifact(path)
    except Exception:
        return {}
    if not isinstance(loaded, dict) or _artifact_run_id(loaded) != str(entry.get("run_id") or ""):
        return {}
    entry["artifact"] = loaded
    return loaded


def seed_map_batch_history(
    state: MutableMapping[str, Any],
    artifact: dict[str, Any],
    *,
    artifact_path: str = "",
) -> None:
    run_id = _artifact_run_id(artifact) if isinstance(artifact, dict) else ""
    history = _valid_map_batch_entries(state)
    if run_id and any(str(entry.get("run_id") or "") == run_id for entry in history):
        return
    append_map_batch_history(state, artifact, artifact_path=artifact_path)


def move_map_batch_history(state: MutableMapping[str, Any], delta: int) -> dict[str, Any]:
    history = _valid_map_batch_entries(state)
    if not history:
        state["map_batch_history"] = []
        state["map_batch_index"] = -1
        return map_batch_navigation_state(state)
    index = _clamped_map_batch_index(state, len(history))
    state["map_batch_index"] = min(max(index + int(delta), 0), len(history) - 1)
    return map_batch_navigation_state(state)


def _format_batch_timestamp(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return "timestamp unavailable"
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return text
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _short_run_id(run_id: str) -> str:
    if not run_id:
        return "run unavailable"
    suffix = run_id.rsplit("_", 1)[-1]
    return suffix[:12] if suffix else run_id[:12]


def _prompt_count(artifact: dict[str, Any]) -> int:
    summary = artifact.get("summary") if isinstance(artifact.get("summary"), dict) else {}
    try:
        count = int(summary.get("prompt_count"))
        if count >= 0:
            return count
    except (TypeError, ValueError):
        pass
    prompts = artifact.get("prompts")
    return len(prompts) if isinstance(prompts, list) else 0


def _trim_excerpt(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    if limit <= 3:
        return "." * max(limit, 0)
    return text[: limit - 3].rstrip() + "..."


def _first_prompt_excerpt(artifact: dict[str, Any], limit: int) -> str:
    prompts = artifact.get("prompts")
    first = prompts[0] if isinstance(prompts, list) and prompts and isinstance(prompts[0], dict) else {}
    text = " ".join(str(first.get("prompt") or "").split())
    if not text:
        return "prompt unavailable"
    return _trim_excerpt(text, limit)


def map_batch_navigation_state(
    state: MutableMapping[str, Any],
    *,
    excerpt_limit: int = 88,
) -> dict[str, Any]:
    history = _valid_map_batch_entries(state)
    total = len(history)
    index = _clamped_map_batch_index(state, total)
    state["map_batch_history"] = history
    state["map_batch_index"] = index
    if index < 0:
        return {
            "artifact": {},
            "run_id": "",
            "index": -1,
            "total": 0,
            "label": "Batch 0 / 0",
            "timestamp": "timestamp unavailable",
            "short_run_id": "run unavailable",
            "prompt_count": 0,
            "prompt_count_label": "0 prompts",
            "first_prompt_excerpt": "prompt unavailable",
            "can_previous": False,
            "can_next": False,
        }

    _evict_inactive_map_batch_artifacts(history, index)
    entry = history[index]
    artifact = _entry_artifact(entry)
    run_id = _artifact_run_id(artifact) or str(entry.get("run_id") or "")
    prompt_count = _prompt_count(artifact) if artifact else int(entry.get("prompt_count") or 0)
    prompt_count_label = f"{prompt_count} prompt{'s' if prompt_count != 1 else ''}"
    excerpt = _first_prompt_excerpt(artifact, excerpt_limit)
    if excerpt == "prompt unavailable" and entry.get("first_prompt"):
        excerpt = _trim_excerpt(str(entry["first_prompt"]), excerpt_limit)
    return {
        "artifact": artifact,
        "run_id": run_id,
        "index": index,
        "total": total,
        "label": f"Batch {index + 1} / {total}",
        "timestamp": _format_batch_timestamp(artifact.get("created_at") or entry.get("created_at")),
        "short_run_id": _short_run_id(run_id),
        "prompt_count": prompt_count,
        "prompt_count_label": prompt_count_label,
        "first_prompt_excerpt": excerpt,
        "can_previous": index > 0,
        "can_next": index < total - 1,
    }
