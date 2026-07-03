from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glass_skull.router_models import DEFAULT_BEST_MODEL_DIR, DEFAULT_ROUTER_PRESET_PATH, write_router_preset


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a Glass Skull llama.cpp router preset from local base GGUF models.")
    parser.add_argument("--model-dir", default=str(DEFAULT_BEST_MODEL_DIR), help="Directory containing GGUF files.")
    parser.add_argument("--output", default=str(DEFAULT_ROUTER_PRESET_PATH), help="Router preset INI path to write.")
    args = parser.parse_args()

    presets = write_router_preset(args.output, args.model_dir)
    print(f"Wrote {len(presets)} router model preset(s) to {args.output}")
    for preset in presets:
        suffix = " + MTP" if preset.draft_model_path else ""
        print(f"- {preset.alias}{suffix}: {preset.model_path}")


if __name__ == "__main__":
    main()
