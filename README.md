# Operation Glass Skull

Glass Skull is a local Streamlit cockpit for running GGUF models through llama.cpp and visualizing the activity returned by the local Glass Skull trace endpoint.

The app is intentionally local-only:

- chat goes to a local llama.cpp server
- model metadata comes from the configured GGUF file
- trace data comes from `/glass-skull/trace` when the managed llama.cpp patch is present
- direct activation steering is always attached to local requests; an empty target set is a no-op
- run artifacts, chats, logs, and workspace data stay under `data/`

## Quick Start

```bash
cd ~/repos/glass-skull
source .venv/bin/activate
pip install -r requirements.txt
python -m compileall main.py glass_skull scripts smoke_check.py
python smoke_check.py
streamlit run main.py --theme.base dark
```

Or use the launcher:

```bash
START_LLAMA_CPP=0 ./run_glass_skull.sh
```

Set `START_LLAMA_CPP=1` and configure these environment variables when you want the launcher to start llama.cpp too:

```bash
LLAMA_MODEL_PATH=/path/to/model.gguf
LLAMA_MODEL_ALIAS=local-model
LLAMA_PORT=8080
./run_glass_skull.sh
```

By default, the launcher starts the repo-managed patched server at
`managed/llama.cpp-glass/build/bin/llama-server`. Set `LLAMA_SERVER_BIN=/path/to/llama-server`
only when intentionally overriding that managed binary.

## Local llama.cpp

The managed local source lives at:

```text
managed/llama.cpp-glass/
```

The local patch file lives at:

```text
patches/llama.cpp-glass/0001-glass-skull-direct-activation-steering.patch
```

Use the setup helper when the managed checkout needs to be prepared:

```bash
python scripts/setup_llama_cpp_glass.py
```

Expected local binaries:

```text
managed/llama.cpp-glass/build/bin/llama-server
```

The app settings default to this managed server path. External local builds can still be used by explicitly setting `LLAMA_SERVER_BIN` or editing the app settings field.

## App Workflow

1. Start or point the app at a patched llama.cpp router server.
2. Choose the active model from the Command Deck model dropdown. The router model list is auto-refreshed once on launch and can be refreshed manually from `Settings`.
3. Use `Settings` to inspect GGUF metadata and check the local server when needed.
4. Send a prompt in `Run`.
5. If the local server exposes `/glass-skull/trace`, Glass Skull stores prompt tokens and layer input summaries.
6. The app generates a run artifact containing prompt, output, trace rows, behavior scores, and diagnostics.
7. `Map` renders the activation canvas and supporting tables.
8. `Steer` validates optional direct activation node targets such as `L36-N175`; no selected nodes means no steering delta.
9. `Reports` lists saved run reports.

## Data Layout

```text
data/chats/              saved local transcripts
data/experiments/        batch run artifacts and CSV summaries
data/logs/               SQLite run log and llama.cpp log output
data/prompt_sets/        tracked sample prompt sets
```

Runtime data is ignored by git except for tracked sample prompts.

## Validation

```bash
python -m compileall main.py glass_skull scripts smoke_check.py
python smoke_check.py
```

The smoke check stubs local llama.cpp HTTP calls, verifies run artifacts and activation-map payloads, checks GGUF tensor parsing, and exercises local batch execution.
