from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import TOOLTIP_DIR


STEER_CONTROL_METADATA: list[dict[str, str]] = [
    {
        "control_id": "direct_steering_enabled",
        "title": "Enable Direct Steering",
        "control_type": "toggle",
        "typical_values": "Off until targets validate and the backend advertises support.",
        "use": "Use it to include direct activation steering in the next local chat request.",
        "downside": "Unsupported backends reject the request rather than falling back.",
    },
    {
        "control_id": "direct_steering_targets",
        "title": "Target Node IDs",
        "control_type": "text area",
        "typical_values": "L36-N175, L40-N18, or one ID per line.",
        "use": "Use it to choose Activation Map nodes as steering targets.",
        "downside": "Malformed IDs are rejected before a request is sent.",
    },
    {
        "control_id": "direct_steering_direction",
        "title": "Direction",
        "control_type": "dropdown",
        "typical_values": "Toward or Away.",
        "use": "Use Toward for positive steering and Away for negative steering.",
        "downside": "Away sends a negative strength, so verify direction before running.",
    },
    {
        "control_id": "direct_steering_strength",
        "title": "Strength",
        "control_type": "slider",
        "typical_values": "0.0 to 2.0; default 0.4.",
        "use": "Increase it for stronger direct activation steering or reduce it for subtler changes.",
        "downside": "High strength can degrade coherence or overpower the base model.",
    },
    {
        "control_id": "direct_steering_token_scope",
        "title": "Token Scope",
        "control_type": "dropdown",
        "typical_values": "All tokens, Prompt tokens, or Generated tokens.",
        "use": "Use it to choose where the direct activation steering applies.",
        "downside": "A scope that misses the relevant tokens may produce little visible change.",
    },
]


def _path(scope: str) -> Path:
    return TOOLTIP_DIR / f"{scope}_tooltips.json"


def _read_tooltips(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    if not isinstance(payload, dict):
        return {}
    return {str(key): value for key, value in payload.items() if isinstance(value, dict)}


def _generate_tooltip(item: dict[str, str]) -> dict[str, str]:
    title = item.get("title") or item.get("control_id") or "Control"
    control_type = item.get("control_type", "control")
    typical = item.get("typical_values", "Use the defaults unless a run requires a change.")
    practical_use = item.get("use", "Use it when that part of the Steer workflow needs adjustment.")
    warning = item.get("downside", "Changing it can affect the current run.")
    return {
        "control_id": str(item.get("control_id", "")),
        "title": title,
        "explanation": f"{title} is a {control_type} in the Steer workflow. Changing it updates direct activation steering for the next local run.",
        "practical_use": f"Typical values: {typical} {practical_use}",
        "warning_if_any": warning,
    }


def ensure_tooltips(scope: str, metadata: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    path = _path(scope)
    path.parent.mkdir(parents=True, exist_ok=True)
    tooltips = _read_tooltips(path)
    changed = False
    for item in metadata:
        control_id = str(item.get("control_id", "")).strip()
        if not control_id or control_id in tooltips:
            continue
        tooltips[control_id] = _generate_tooltip(item)
        changed = True
    if changed or not path.exists():
        path.write_text(json.dumps(tooltips, indent=2, sort_keys=True), encoding="utf-8")
    return tooltips


def tooltip_text(entry: dict[str, Any] | None) -> str | None:
    if not isinstance(entry, dict):
        return None
    parts = [
        str(entry.get("title", "")).strip(),
        str(entry.get("explanation", "")).strip(),
        str(entry.get("practical_use", "")).strip(),
        str(entry.get("warning_if_any", "")).strip(),
    ]
    text = " ".join(part for part in parts if part)
    return text or None
