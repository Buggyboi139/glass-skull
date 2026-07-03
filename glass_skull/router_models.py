from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


DEFAULT_BEST_MODEL_DIR = Path("/home/dsmason321/models/Best")
DEFAULT_ROUTER_PRESET_PATH = Path("data/generated/router_models.ini")

_SUPPORT_MODEL_MARKERS = ("assistant", "mmproj", "eagle")
_PLACEHOLDER_MODEL_IDS = {"default", "local"}


@dataclass(frozen=True)
class RouterModelPreset:
    alias: str
    model_path: Path
    ctx_size: int
    draft_model_path: Path | None = None
    spec_draft_n_max: int | None = None


def is_selectable_base_model(path: str | Path) -> bool:
    path = Path(path)
    if path.suffix.lower() != ".gguf":
        return False
    name = path.name.lower()
    return not any(marker in name for marker in _SUPPORT_MODEL_MARKERS)


def router_model_id(item: dict) -> str:
    return str(item.get("id") or item.get("model") or item.get("name") or "").strip()


def router_model_status_value(item: dict) -> str:
    status = item.get("status")
    if isinstance(status, dict):
        return str(status.get("value") or "").strip().lower()
    return str(status or "").strip().lower()


def is_router_placeholder_model_id(model_id: str) -> bool:
    return model_id.strip().lower() in _PLACEHOLDER_MODEL_IDS


def select_router_model_id(items: list[dict]) -> str | None:
    real_items = [
        item
        for item in items
        if isinstance(item, dict)
        and router_model_id(item)
        and not is_router_placeholder_model_id(router_model_id(item))
    ]
    for item in real_items:
        if router_model_status_value(item) == "loaded":
            return router_model_id(item)
    if real_items:
        return router_model_id(real_items[0])
    return None


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return re.sub(r"-+", "-", slug)


def _base_alias(path: Path) -> str:
    name = path.name.lower()
    if name == "gemma-4-31b-it-qat-uncensored-heretic-q4_0.gguf":
        return "gemma4-31b-qat"
    return _slug(path.stem)


def _ctx_size(path: Path) -> int:
    name = path.name.lower()
    if "31b" in name and "gemma" in name:
        return 96000
    if "35b" in name and "qwen" in name:
        return 128000
    if "26b" in name and "qat" in name:
        return 128000
    if "26b" in name:
        return 32000
    return 32000


def _draft_for_base(path: Path, model_dir: Path) -> tuple[Path | None, int | None]:
    name = path.name.lower()
    if name == "gemma-4-31b-it-qat-uncensored-heretic-q4_0.gguf":
        draft = model_dir / "gemma-4-31B-it-qat-q4_0-unquantized-assistant-Q8_0.gguf"
        return (draft, 3) if draft.exists() else (None, None)
    if name == "h-gemma-4-26b-heretic-q8.gguf":
        draft = model_dir / "A-gemma-4-26B-assistant-Q8_W.gguf"
        return (draft, 1) if draft.exists() else (None, None)
    if name == "h-gemma-4-26b-qat-heretic-q4.gguf":
        draft = model_dir / "A-gemma-4-26b-assistant-Q4_W.gguf"
        return (draft, 1) if draft.exists() else (None, None)
    return None, None


def _sort_key(path: Path) -> tuple[int, str]:
    alias = _base_alias(path)
    if alias == "gemma4-31b-qat":
        return (0, alias)
    return (10, alias)


def discover_base_models(model_dir: str | Path = DEFAULT_BEST_MODEL_DIR) -> list[Path]:
    model_dir = Path(model_dir).expanduser()
    if not model_dir.exists():
        return []
    return sorted(
        (path for path in model_dir.iterdir() if path.is_file() and is_selectable_base_model(path)),
        key=_sort_key,
    )


def build_router_presets(model_dir: str | Path = DEFAULT_BEST_MODEL_DIR) -> list[RouterModelPreset]:
    model_dir = Path(model_dir).expanduser()
    presets: list[RouterModelPreset] = []
    for model_path in discover_base_models(model_dir):
        alias = _base_alias(model_path)
        ctx_size = _ctx_size(model_path)
        draft_path, draft_n_max = _draft_for_base(model_path, model_dir)
        if draft_path is not None:
            presets.append(
                RouterModelPreset(
                    alias=f"{alias}-mtp",
                    model_path=model_path,
                    ctx_size=ctx_size,
                    draft_model_path=draft_path,
                    spec_draft_n_max=draft_n_max,
                )
            )
        presets.append(RouterModelPreset(alias=alias, model_path=model_path, ctx_size=ctx_size))
    return presets


def render_router_preset_ini(presets: list[RouterModelPreset]) -> str:
    lines = [
        "version = 1",
        "",
        "[*]",
        "threads = 16",
        "threads-batch = 16",
        "parallel = 1",
        "ngl = 999",
        "flash-attn = on",
        "cache-type-k = q4_0",
        "cache-type-v = q4_0",
        "numa = isolate",
        "b = 2048",
        "ub = 2048",
        "no-mmap = true",
        "jinja = true",
        "temp = 0.2",
        "top-p = 0.85",
        "top-k = 20",
        "",
    ]
    for preset in presets:
        lines.extend(
            [
                f"[{preset.alias}]",
                f"model = {preset.model_path}",
                f"ctx-size = {preset.ctx_size}",
            ]
        )
        if preset.draft_model_path is not None:
            lines.extend(
                [
                    f"model-draft = {preset.draft_model_path}",
                    "spec-type = draft-mtp",
                    f"spec-draft-n-max = {preset.spec_draft_n_max or 1}",
                ]
            )
        lines.extend(["fit = off", ""])
    return "\n".join(lines).rstrip() + "\n"


def write_router_preset(
    output_path: str | Path = DEFAULT_ROUTER_PRESET_PATH,
    model_dir: str | Path = DEFAULT_BEST_MODEL_DIR,
) -> list[RouterModelPreset]:
    output_path = Path(output_path).expanduser()
    presets = build_router_presets(model_dir)
    if not presets:
        raise RuntimeError(f"No selectable base GGUF models found under {Path(model_dir).expanduser()}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_router_preset_ini(presets), encoding="utf-8")
    return presets
