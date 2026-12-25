#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PORT="${STREAMLIT_SERVER_PORT:-8501}"
ADDRESS="${STREAMLIT_SERVER_ADDRESS:-localhost}"
STREAMLIT_SERVER_HEADLESS="${STREAMLIT_SERVER_HEADLESS:-true}"
START_LLAMA_CPP="${START_LLAMA_CPP:-1}"
LLAMA_HOST="${LLAMA_HOST:-127.0.0.1}"
LLAMA_PORT="${LLAMA_PORT:-8080}"
LLAMA_ROUTER_MODE="${LLAMA_ROUTER_MODE:-1}"
LLAMA_MODELS_DIR="${LLAMA_MODELS_DIR:-/home/dsmason321/models/Best}"
LLAMA_MODELS_PRESET="${LLAMA_MODELS_PRESET:-$SCRIPT_DIR/data/generated/router_models.ini}"
LLAMA_MODELS_MAX="${LLAMA_MODELS_MAX:-1}"
LLAMA_ROUTER_AUTOGENERATE_PRESET="${LLAMA_ROUTER_AUTOGENERATE_PRESET:-1}"
LLAMA_MODEL_PATH="${LLAMA_MODEL_PATH:-}"
LLAMA_MODEL_ALIAS="${LLAMA_MODEL_ALIAS:-}"
LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-}"
LLAMA_LOG_FILE="${LLAMA_LOG_FILE:-$SCRIPT_DIR/data/logs/llama-server.log}"
LLAMA_EXTRA_ARGS="${LLAMA_EXTRA_ARGS:---jinja --flash-attn auto --cache-type-k q4_0 --cache-type-v q4_0 --no-mmap}"
LLAMA_N_GPU_LAYERS="${LLAMA_N_GPU_LAYERS:-999}"
SKIP_PIP_INSTALL="${SKIP_PIP_INSTALL:-0}"
PIP_INSTALL_MODE="${PIP_INSTALL_MODE:-auto}"
SKIP_SMOKE_CHECK="${SKIP_SMOKE_CHECK:-0}"
MANAGED_LLAMA_SERVER_BIN="$SCRIPT_DIR/managed/llama.cpp-glass/build/bin/llama-server"
LLAMA_PID=""

stop_llama_cpp() {
    local pid="${LLAMA_PID:-}"
    if [[ -z "$pid" ]] || ! kill -0 "$pid" >/dev/null 2>&1; then
        return
    fi

    local pgid
    pgid="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d '[:space:]' || true)"
    if [[ -n "$pgid" ]]; then
        echo
        echo "Stopping llama.cpp process group $pgid"
        kill -- "-$pgid" >/dev/null 2>&1 || true
        for _ in $(seq 1 20); do
            if ! kill -0 "$pid" >/dev/null 2>&1; then
                wait "$pid" >/dev/null 2>&1 || true
                return
            fi
            sleep 0.25
        done
        kill -9 -- "-$pgid" >/dev/null 2>&1 || true
    else
        echo
        echo "Stopping llama.cpp server pid $pid"
        kill "$pid" >/dev/null 2>&1 || true
    fi
    wait "$pid" >/dev/null 2>&1 || true
}

on_exit() {
    status=$?
    stop_llama_cpp
    if [[ $status -ne 0 && $status -ne 130 && -t 0 ]]; then
        echo
        echo "Glass Skull stopped with exit code $status."
        read -r -p "Press Enter to close this window..."
    fi
    exit "$status"
}
trap on_exit EXIT

log() {
    echo
    echo "==> $*"
}

require_command() {
    if ! command -v "$1" >/dev/null 2>&1; then
        echo "Missing required command: $1" >&2
        exit 1
    fi
}

requirements_available() {
    python - <<'PY'
import importlib.util
import sys

required = ("streamlit", "plotly", "pandas", "numpy", "gguf")
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    print("Missing Python packages: " + ", ".join(missing), file=sys.stderr)
    sys.exit(1)
PY
}

install_python_requirements() {
    log "Installing Python requirements"
    python -m pip install -r requirements.txt
}

port_is_open() {
    python3 - "$1" "$2" <<'PY'
import socket
import sys

host = sys.argv[1]
port = int(sys.argv[2])
sock = socket.socket()
sock.settimeout(0.25)
try:
    sock.connect((host, port))
except OSError:
    sys.exit(1)
finally:
    sock.close()
sys.exit(0)
PY
}

find_llama_server_bin() {
    if [[ -n "$LLAMA_SERVER_BIN" ]]; then
        echo "$LLAMA_SERVER_BIN"
        return
    fi
    echo "$MANAGED_LLAMA_SERVER_BIN"
}

check_no_existing_llama() {
    if command -v pgrep >/dev/null 2>&1; then
        local existing
        existing="$(pgrep -af '(^|/)(llama-server|llama.cpp)( |$)' || true)"
        if [[ -n "$existing" ]]; then
            echo "Refusing to start llama.cpp because another llama.cpp process appears to be running:" >&2
            echo "$existing" >&2
            echo >&2
            echo "Stop that process first, or run with START_LLAMA_CPP=0 to launch only Glass Skull." >&2
            exit 1
        fi
    fi

    if port_is_open "$LLAMA_HOST" "$LLAMA_PORT"; then
        echo "Refusing to start llama.cpp because $LLAMA_HOST:$LLAMA_PORT is already accepting connections." >&2
        echo "Stop the existing server or change LLAMA_PORT." >&2
        exit 1
    fi
}

wait_for_llama() {
    local url="http://$LLAMA_HOST:$LLAMA_PORT/v1/models"
    local attempts=90
    for _ in $(seq 1 "$attempts"); do
        if ! kill -0 "$LLAMA_PID" >/dev/null 2>&1; then
            echo "llama.cpp server exited during startup. Last log lines:" >&2
            tail -80 "$LLAMA_LOG_FILE" >&2 || true
            exit 1
        fi
        if python3 - "$url" <<'PY'
import json
import sys
import urllib.request

try:
    with urllib.request.urlopen(sys.argv[1], timeout=1.0) as resp:
        json.loads(resp.read().decode("utf-8"))
except Exception:
    sys.exit(1)
sys.exit(0)
PY
        then
            return 0
        fi
        sleep 2
    done

    echo "Timed out waiting for llama.cpp at $url. Last log lines:" >&2
    tail -80 "$LLAMA_LOG_FILE" >&2 || true
    exit 1
}

verify_glass_trace_activation_support() {
    local url="http://$LLAMA_HOST:$LLAMA_PORT/glass-skull/info"
    local models_url="http://$LLAMA_HOST:$LLAMA_PORT/v1/models"
    python3 - "$url" "$models_url" <<'PY'
import json
import sys
import urllib.request
from urllib.parse import urlencode

from glass_skull.router_models import select_router_model_id

url = sys.argv[1]
models_url = sys.argv[2]

model = ""
try:
    with urllib.request.urlopen(models_url, timeout=5.0) as resp:
        models_payload = json.loads(resp.read().decode("utf-8"))
    items = [item for item in models_payload.get("data", []) if isinstance(item, dict)]
    model = select_router_model_id(items) or ""
except Exception:
    model = ""

if model:
    url = url + "?" + urlencode({"model": model})

try:
    with urllib.request.urlopen(url, timeout=300.0) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
except Exception as exc:
    print(f"Could not read Glass Skull trace capabilities from {url}: {exc}", file=sys.stderr)
    sys.exit(1)

trace = payload.get("capabilities", {}).get("trace", {})
activations = trace.get("activations", {})
layer_inputs = trace.get("layer_inputs", {})
if activations.get("supported") is True or layer_inputs.get("supported") is True:
    sys.exit(0)

reason = activations.get("reason") or layer_inputs.get("reason") or "activation capture is not advertised"
print("The running llama-server exposes /glass-skull/trace but does not support activation capture.", file=sys.stderr)
print(f"Reason: {reason}", file=sys.stderr)
print("Use the repo-managed patched binary at managed/llama.cpp-glass/build/bin/llama-server, or rebuild it with scripts/setup_llama_cpp_glass.py.", file=sys.stderr)
sys.exit(1)
PY
}

start_llama_cpp() {
    if [[ "$START_LLAMA_CPP" == "0" || "$START_LLAMA_CPP" == "false" ]]; then
        log "Skipping llama.cpp startup because START_LLAMA_CPP=$START_LLAMA_CPP"
        return
    fi

    local server_bin
    server_bin="$(find_llama_server_bin)"
    if [[ ! -x "$server_bin" ]]; then
        echo "llama-server binary not found or not executable: $server_bin" >&2
        echo "Build it first, or set LLAMA_SERVER_BIN=/path/to/llama-server." >&2
        exit 1
    fi
    local router_mode_lower
    router_mode_lower="$(printf '%s' "$LLAMA_ROUTER_MODE" | tr '[:upper:]' '[:lower:]')"
    local use_router=0
    if [[ "$router_mode_lower" == "1" || "$router_mode_lower" == "true" || "$router_mode_lower" == "yes" ]]; then
        use_router=1
    fi

    if [[ "$use_router" == "0" && ! -f "$LLAMA_MODEL_PATH" ]]; then
        echo "GGUF model path does not exist: $LLAMA_MODEL_PATH" >&2
        echo "Set LLAMA_MODEL_PATH=/path/to/model.gguf, or run with LLAMA_ROUTER_MODE=1." >&2
        exit 1
    fi

    if [[ "$use_router" == "1" ]]; then
        if [[ "$LLAMA_ROUTER_AUTOGENERATE_PRESET" == "1" || "$LLAMA_ROUTER_AUTOGENERATE_PRESET" == "true" ]]; then
            log "Generating llama.cpp router preset"
            python scripts/build_router_models.py --model-dir "$LLAMA_MODELS_DIR" --output "$LLAMA_MODELS_PRESET"
        elif [[ ! -f "$LLAMA_MODELS_PRESET" ]]; then
            echo "Router preset path does not exist: $LLAMA_MODELS_PRESET" >&2
            echo "Set LLAMA_MODELS_PRESET=/path/to/models.ini, or enable LLAMA_ROUTER_AUTOGENERATE_PRESET=1." >&2
            exit 1
        fi
    fi

    check_no_existing_llama

    mkdir -p "$(dirname "$LLAMA_LOG_FILE")"
    log "Starting llama.cpp on http://$LLAMA_HOST:$LLAMA_PORT"
    echo "Managed llama.cpp binary: $MANAGED_LLAMA_SERVER_BIN"
    if [[ -n "$LLAMA_SERVER_BIN" ]]; then
        echo "LLAMA_SERVER_BIN override: $server_bin"
    else
        echo "llama.cpp binary: $server_bin"
    fi
    export GLASS_SKULL_LLAMA_SERVER="$server_bin"
    echo "llama.cpp log: $LLAMA_LOG_FILE"

    # shellcheck disable=SC2206
    local extra_args=( $LLAMA_EXTRA_ARGS )
    local alias_args=()
    if [[ -n "$LLAMA_MODEL_ALIAS" ]]; then
        alias_args=(--alias "$LLAMA_MODEL_ALIAS")
    fi
    if [[ "$use_router" == "1" ]]; then
        echo "llama.cpp router preset: $LLAMA_MODELS_PRESET"
        setsid "$server_bin" \
            --models-preset "$LLAMA_MODELS_PRESET" \
            --models-max "$LLAMA_MODELS_MAX" \
            --models-autoload \
            --no-warmup \
            --host "$LLAMA_HOST" \
            --port "$LLAMA_PORT" \
            --offline \
            --reasoning off \
            --reasoning-budget 0 \
            >"$LLAMA_LOG_FILE" 2>&1 &
    else
        setsid "$server_bin" \
            -m "$LLAMA_MODEL_PATH" \
            --host "$LLAMA_HOST" \
            --port "$LLAMA_PORT" \
            --offline \
            -ngl "$LLAMA_N_GPU_LAYERS" \
            "${alias_args[@]}" \
            --reasoning off \
            --reasoning-budget 0 \
            "${extra_args[@]}" \
            >"$LLAMA_LOG_FILE" 2>&1 &
    fi
    LLAMA_PID="$!"

    wait_for_llama
    verify_glass_trace_activation_support
    log "llama.cpp is ready"
}

require_command python3
require_command setsid
require_command ps

log "Starting Glass Skull from $SCRIPT_DIR"

venv_created=0
if [[ ! -d .venv ]]; then
    log "Creating local Python environment"
    python3 -m venv .venv
    venv_created=1
fi

# shellcheck source=/dev/null
source .venv/bin/activate

if [[ "$SKIP_PIP_INSTALL" == "1" || "$SKIP_PIP_INSTALL" == "true" ]]; then
    log "Skipping Python requirement install because SKIP_PIP_INSTALL=$SKIP_PIP_INSTALL"
elif [[ "$PIP_INSTALL_MODE" == "always" ]]; then
    install_python_requirements
elif [[ "$venv_created" == "1" ]]; then
    install_python_requirements
elif requirements_available; then
    log "Python environment already exists; skipping requirement install"
else
    install_python_requirements
fi

log "Running startup checks"
python -m compileall main.py glass_skull scripts smoke_check.py
if [[ "$SKIP_SMOKE_CHECK" == "1" || "$SKIP_SMOKE_CHECK" == "true" ]]; then
    log "Skipping smoke check because SKIP_SMOKE_CHECK=$SKIP_SMOKE_CHECK"
else
    GLASS_SKULL_DATA_DIR="${GLASS_SKULL_SMOKE_DATA_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/glass-skull-smoke.XXXXXX")}" python smoke_check.py
fi

start_llama_cpp

log "Launching Streamlit"
echo "Open this URL in your browser:"
echo "http://$ADDRESS:$PORT"
echo "llama.cpp: http://$LLAMA_HOST:$LLAMA_PORT"
echo

export STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
# the page is drawn dark: on a light base, Streamlit's own messages can't be read on it
export STREAMLIT_THEME_BASE=dark
python -m streamlit run main.py --server.address "$ADDRESS" --server.port "$PORT" --server.headless "$STREAMLIT_SERVER_HEADLESS"
