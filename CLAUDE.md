# Glass Skull Instructions

## Project Shape

Glass Skull is a local-only Streamlit cockpit for running GGUF models through a
patched llama.cpp server. It captures `/glass-skull/trace` data, visualizes
activation paths, stores local run artifacts, and sends direct activation
steering or activation patch payloads back to the same local server.

The Command Deck has four workspace tabs behind a persisted segmented
control: "Micro - Node Mapping" (the original Run/Map/Steer/Reports flow),
"Activation Graft" (contrast-pair concept steering), "Jacobian Lens"
(layer-wise readout and intervention), and "Chat" (a minimal chat that can
apply a saved graft concept to every reply). Keep them separate; the graft,
lens, and chat workflows must not leak controls into or alter the micro
workflow.

The app intentionally avoids hosted model APIs. Chat, trace data, model
metadata, steering, reports, annotations, logs, and run artifacts
are local.

`LLM.txt` is the deeper handoff document. Read it before broad feature work or
contract changes, but verify claims against source when behavior matters.

## Working Rules

- Inspect `git status --short` before editing. Do not revert, overwrite, or
  reformat unrelated user changes.
- Keep edits scoped to the requested module and behavior. Prefer existing local
  patterns over new abstractions.
- Use `rg` and `rg --files` for search.
- Treat `data/` as runtime/local state except for tracked samples and defaults.
  Do not delete run artifacts, logs, chats, annotations, prompt sets, or model
  files unless the user explicitly asks.
- Avoid network-dependent setup unless the task explicitly requires it.
- Do not casually edit `managed/llama.cpp-glass/`. llama.cpp behavior changes
  should normally be represented in `patches/llama.cpp-glass/` and applied with
  `scripts/setup_llama_cpp_glass.py`.
- User-facing behavior changes should include focused tests or `smoke_check.py`
  coverage when practical.

## Repository Map

- `main.py`: Streamlit app shell, tab rendering, send lifecycle, settings, and
  UI orchestration.
- `glass_skull/llama_client.py`: llama.cpp HTTP client, capability detection,
  response parsing, reasoning stripping, trace/generation/tokenize calls.
- `glass_skull/run_artifacts.py`: run artifact normalization, trace rows, CSV
  derivations, and heatmap data.
- `glass_skull/activation_map.py`: activation-map payload construction,
  diagnostics, path ranking, and selected node details.
- `glass_skull/activation_map_view.py`: HTML/JS renderer for the activation map.
- `glass_skull/direct_activation_steering.py`: node ID parsing and direct
  activation steering payload construction.
- `glass_skull/activation_patch.py`: activation patch recipe validation and
  backend payload construction.
- `glass_skull/activation_graft.py`: contrast-pair concept vectors (trace
  positive/negative pairs, average per-layer deltas, apply as per-target-delta
  steering) plus concept/run persistence for the Activation Graft tab.
- `glass_skull/ui_settings.py`: persisted UI settings (`data/ui_settings.json`)
  and the keep-alive that stops Streamlit widget cleanup from wiping settings
  when an early `st.rerun()` or a hidden workspace tab skips their widgets.
- `glass_skull/experiment_store.py`: run directories, experiments disk cap
  (`prune_experiments`), and pinned-run exemptions.
- `glass_skull/router_models.py`: local GGUF discovery and llama.cpp router
  preset generation.
- `glass_skull/config.py` and `glass_skull/llama_paths.py`: local path defaults,
  data directories, and managed llama.cpp paths.
- `scripts/build_router_models.py`: writes `data/generated/router_models.ini`
  from local GGUF files.
- `scripts/setup_llama_cpp_glass.py`: clones/checks out pinned llama.cpp,
  applies patches, and builds `llama-server`.
- `run_glass_skull.sh`: launcher that creates/uses `.venv`, runs startup
  checks, optionally starts llama.cpp, then launches Streamlit.
- `smoke_check.py`: broad Python regression/smoke suite with fake llama.cpp
  calls.
- `tests/`: focused pytest coverage for contracts, router models, send
  lifecycle, map comparer, UI validator, steering, and activation patch logic.
- `patches/llama.cpp-glass/`: maintained patch series for the managed
  llama.cpp checkout.

## Common Commands

From the repo root:

```bash
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests -q
python -m compileall main.py glass_skull scripts smoke_check.py
python smoke_check.py
bash -n run_glass_skull.sh
```

Run the Streamlit app without starting llama.cpp:

```bash
START_LLAMA_CPP=0 ./run_glass_skull.sh
```

Run the launcher with the managed llama.cpp router:

```bash
./run_glass_skull.sh
```

Prepare or rebuild the managed patched llama.cpp checkout only when that is the
actual task:

```bash
python scripts/setup_llama_cpp_glass.py
```

Use narrower pytest commands while iterating, then run the relevant broader
suite before reporting success.

## Runtime Contracts

Preserve these local server endpoints and request families unless the user asks
for a contract change:

- `GET /v1/models`
- `POST /v1/chat/completions`
- fallback `POST /completion`
- `POST /tokenize`
- `GET /glass-skull/info`
- `POST /glass-skull/trace`
- `glass_skull.direct_activation_steering`
- `metadata.glass_skull.direct_activation_steering`
- `glass_skull.activation_patch`
- `metadata.glass_skull.activation_patch`

Direct activation steering uses Activation Map node IDs as hook coordinates.
Preserve the `L<layer>-N<node>` identity mapping to `resid_pre` layer inputs.
Empty steering target text is a no-op payload. Invalid nonempty targets should
block generation client-side.

Steering target objects may carry an optional per-target `delta` that
overrides the request-level strength verbatim (advertised as
`capabilities.direct_activation_steering.per_target_delta`). Activation Graft
depends on this to apply concept vectors dim-by-dim; preserve it.

Activation patch recipes are a separate vector-dependent workflow. Do not
conflate them with direct activation steering.

## Launcher And Models

The default managed server path is:

```text
managed/llama.cpp-glass/build/bin/llama-server
```

The launcher defaults to llama.cpp router mode:

- model directory: `/home/dsmason321/models/Best`
- generated preset: `data/generated/router_models.ini`
- one loaded model at a time by default
- support GGUFs such as assistant, mmproj, and eagle files are filtered out of
  selectable base model presets

Important environment variables:

- `START_LLAMA_CPP`
- `LLAMA_ROUTER_MODE`
- `LLAMA_MODELS_DIR`
- `LLAMA_MODELS_PRESET`
- `LLAMA_MODELS_MAX`
- `LLAMA_ROUTER_AUTOGENERATE_PRESET`
- `LLAMA_MODEL_PATH`
- `LLAMA_MODEL_ALIAS`
- `LLAMA_HOST`
- `LLAMA_PORT`
- `LLAMA_SERVER_BIN`
- `LLAMA_LOG_FILE`
- `LLAMA_EXTRA_ARGS`
- `LLAMA_N_GPU_LAYERS`
- `SKIP_PIP_INSTALL`
- `PIP_INSTALL_MODE`
- `SKIP_SMOKE_CHECK`
- `STREAMLIT_SERVER_HEADLESS`
- `STREAMLIT_SERVER_PORT`
- `STREAMLIT_SERVER_ADDRESS`

## UI Guidance

The Command Deck opens with a "Workspace" segmented control (key
`command_deck_tab`, persisted) that switches between the top-level tabs:

- `Micro - Node Mapping`: the original flow with sections from
  `glass_skull/ui_local.py` (`Run`, `Map`, `Steer`, `Reports`) plus Settings.
- `Activation Graft`: Build Concept -> Target Prompts -> Run Steering ->
  Results -> Map -> Tweaks, plus Settings.
- `Jacobian Lens`: attach or fit a model-specific lens, chat through it,
  inspect layer-by-token readouts, and build steer/suppress/ablate
  interventions, plus Settings.
- `Chat`: deliberately minimal — a graft dropdown (saved concepts or "No
  graft"), a banner stating exactly what is applied, the message history,
  Send, Clear, and a temporary strength slider (shown only while a graft is
  loaded). No other controls. Applied settings come from the concept's
  newest saved pin (`latest_saved_run_for_concept`) or graft defaults;
  wrong-model concepts are blocked client-side via
  `_graft_concept_model_error` before sending. The slider seeds from the
  loaded graft's strength, applies to sends only, is session-only
  (`graft_chat_strength`, intentionally NOT in `PERSISTED_UI_KEYS`), and
  must never write back to pins, concepts, or graft tab defaults. Chat
  replies use their own generation budget (`GRAFT_CHAT_MAX_NEW_TOKENS`,
  short-story / ~3-paragraph sized) and history window
  (`GRAFT_CHAT_HISTORY_MESSAGES`), not the micro tab's `max_new_tokens`.
  The ➕ popover runs simple Q/A benchmarks (`glass_skull/benchmarks.py`)
  found under `tests/` (question count selectable; optional baseline run
  without the graft, saved on the graft with `mode: "baseline"`) and
  appends the grade to the concept's
  `benchmark_results` via `append_concept_benchmark`; benchmark chat rows
  use role `benchmark`, which `chat_completion` never forwards to the
  model. Keep the runner deliberately simple: files that don't parse as
  question+answer items are skipped, no per-benchmark adapters.

A keyed segmented control is used instead of `st.tabs` because `st.tabs`
resets to the first tab on every rerun. Only the active tab renders, so any
setting that must survive tab switches (or the early `st.rerun()` in the run
lifecycle) must be listed in `PERSISTED_UI_KEYS` in
`glass_skull/ui_settings.py`.

Within Micro, keep the prompt-to-map-to-steer workflow intact. The activation
map is the main operating surface, and `Steer` should consume selected or
tagged map node IDs.

Activation Graft guidance:

- Keep it minimal: no layer/token/dimension controls, no vector editors, no
  neuron-level charts. High-level modes and one-click tweaks only.
- Concept extraction is chat-template aligned: pairs are rendered through
  `/apply-template` (same system prompt and reasoning-off kwargs as
  `chat_completion`) before tracing, so the delta is sampled at the position
  where generation starts. Raw-prompt tracing is a fallback only and is
  flagged on the concept (`summary_stats.template_aligned`).
- Strength is sized per model: `RESID_APPLY_FRACTION` (0.06) of the build-time
  measured resid_pre norm (`summary_stats.mean_resid_norm`), each layer
  normalized to that apply norm. Live-calibrated on gemma-4 31B (~15 of ~250
  resident norm = clean tone shift; ~1.5x loops, ~2x degrades). Concepts
  without resid stats fall back to the fixed `TARGET_APPLY_NORM` (34.0). Do
  not change either constant without re-testing against a real model.
- Payloads keep dims per layer until `NORM_COVERAGE_TARGET` (95%) of the
  layer norm is covered — a fixed small cap silently bends the steering
  direction on wide models (64 dims covered only 59% on a 5376-wide model).
- Graft applies concepts through the per-target-delta steering contract and
  bypasses the manual-UI 64-target cap by constructing its payload directly;
  that is intentional (thousands of dims per layer across the middle band).
- Saved pins and kept concepts are one lifecycle unit: `save_run_pin` keeps
  the concept, unsaving the last pin for a concept releases its keep
  (`unsave_run`), and `release_concept` unsaves every linked pin before
  dropping the keep. `prune_concepts` additionally protects any concept
  referenced by a saved run, so a saved pin can never outlive its concept.
- The graft layer band comes from `_graft_layer_count()` in `main.py`, which
  must read the TOP-LEVEL `layers` field of `/glass-skull/info` (the `model`
  sub-object has no depth). Live server info outranks GGUF-derived
  `model_meta`, and the build click fetches `/glass-skull/info` fresh via
  `_fetch_graft_glass_info()` — session-held `llama_status.glass_info` is
  None on a fresh session and stale after restarts, which once silently
  built 40-layer-model concepts at layers 12-22 (a 32-layer fallback band)
  instead of 16-28; early-layer steering degrades output without shifting
  tone. An unknown depth must BLOCK the build (`_graft_layer_count`
  returns 0; never reintroduce a fixed fallback).

Map interactions to preserve:

- Ctrl/Cmd+click toggles nodes into a multi-selection; Shift+drag box-selects.
  Both auto-submit by REPLACING the steering target list via
  `apply_map_multi_selection()` (component message
  `glass-skull-map-nodes-multi-selected`). Right-click "Send to steering"
  appends a single node. Escape clears only the map highlight, never steering
  text.
- Direct steering supports up to `MAX_DIRECT_ACTIVATION_STEERING_TARGETS` (64)
  targets; the cap is client-side only.
- The map defaults to rank layout (per-layer ordering by activation strength);
  the "Rank layout" toggle restores dimension-indexed positions.

Map performance invariants (do not regress):

- Build map payloads through `cached_map_payload_and_html()` in `main.py`, not
  `build_activation_map_payload()` directly; the memo plus byte-stable HTML is
  what keeps map reruns fast.
- Vector math in `glass_skull/activation_map.py` is numpy-based with a
  per-build vector cache; do not reintroduce per-element Python loops or
  `pd.isna` in per-element paths.
- Map batch history and `behavior_run_history` must not retain full artifacts
  in session state; history entries are path-backed and lazy-loaded
  (artifacts can exceed 1 GB of JSON).

When editing Streamlit UI:

- Preserve stable widget keys and session-state invalidation behavior.
- Do not render artifacts from a stale model as current after model changes.
- Keep controls dense and operational. Do not introduce marketing-page layout
  patterns.
- Prefer existing theme CSS in `glass_skull/ui_theme.py`.
- Be careful with `main.py`: it is large and stateful, so read the nearby
  helper functions before moving UI or lifecycle code.

## Testing Guidance

- Contract and lifecycle changes: add or update focused tests under `tests/`.
- Broad app behavior: run `python smoke_check.py`.
- Syntax/import sanity: run
  `python -m compileall main.py glass_skull scripts smoke_check.py`.
- Launcher changes: run `bash -n run_glass_skull.sh` and relevant launcher
  tests.
- Runtime-data-sensitive checks should use a temporary `GLASS_SKULL_DATA_DIR`
  unless intentionally inspecting real local data.
- llama.cpp patch contract tests are embedded in
  `patches/llama.cpp-glass/0001-glass-skull-direct-activation-steering.patch`
  for the managed llama.cpp checkout. They are not part of the Python smoke
  suite.

## Data And Persistence

Default runtime data lives under `data/`:

- `data/chats/`
- `data/experiments/`
- `data/logs/`
- `data/prompt_sets/`
- `data/activation_patch_recipes/`
- `data/activation_graft/` (concepts and steering runs, small JSON)
- `data/tooltips/`
- `data/node_annotations/`
- `data/ui_settings.json` (persisted UI settings)
- `data/experiments_pins.json` (runs exempt from the disk cap)

Experiments retention: after every run, `prune_experiments()` deletes the
oldest run directories until `data/experiments/` fits under the configurable
cap (default 20 GB, Settings expander, 0 disables). The 3 newest runs and any
pinned runs are never deleted.

Do not remove or rewrite local runtime artifacts as part of normal code changes.
When tests need writeable data, prefer temp directories through
`GLASS_SKULL_DATA_DIR`.

## Jacobian Lens

- The `jlens` command-deck workspace is isolated from Micro, Graft, and Chat state. Model/backend changes must clear its messages, trace, selection, interventions, and attached-lens UI state.
- Lens files live under `data/jlens/lenses/<model-basename>-d<embedding-width>/` and use the jlens GGUF v1 schema. The tracked corpus default is `data/jlens/corpus/sample_corpus.txt`.
- A live server capability check gates attach, fit, direction, and project-out actions. Never send `project_out` to a server that does not advertise `direct_activation_steering.project_out.supported`.
- The patched server owns lens readout, fit-statistic accumulation, and projection math. Python owns the ridge solve, GGUF write/store, heatmap shaping, and UI orchestration.
- `patches/llama.cpp-glass/0002-glass-skull-jacobian-lens.patch` applies after the existing `0001` patch at the pinned llama.cpp commit.
