from __future__ import annotations

import http.client
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable
from urllib.parse import urlencode

from .router_models import select_router_model_id


@dataclass
class LlamaServerStatus:
    url: str
    online: bool
    latency_ms: float | None
    models: list[str]
    glass_available: bool
    glass_info: dict[str, Any]
    steering_supported: bool = False
    direct_activation_steering_status: dict[str, str] | None = None
    activation_patch_supported: bool = False
    error: str | None = None
    model_items: list[dict[str, Any]] = field(default_factory=list)


REASONING_OFF_PARAMS: dict[str, Any] = {
    "reasoning_budget": 0,
    "enable_thinking": False,
    "chat_template_kwargs": {"enable_thinking": False},
}
LOCAL_DIRECT_SYSTEM_PROMPT = (
    "Answer directly and concisely. Do not include reasoning, chain-of-thought, "
    "scratchpad, analysis, explanation sections, or thinking tags."
)


class ServerNoAnswer(RuntimeError):
    """The server refused the connection, dropped it, or didn't answer in time."""


class EmptyReply(RuntimeError):
    """The server answered, but with no assistant text."""


def normalize_base_url(base_url: str) -> str:
    base_url = base_url.strip().rstrip("/")
    if base_url.endswith("/v1"):
        base_url = base_url[:-3]
    return base_url


def _join_url(base_url: str, path: str) -> str:
    return normalize_base_url(base_url) + "/" + path.lstrip("/")


def _append_query(url: str, params: dict[str, str]) -> str:
    clean = {key: value for key, value in params.items() if value}
    if not clean:
        return url
    separator = "&" if "?" in url else "?"
    return url + separator + urlencode(clean)


def _no_answer(url: str, exc: Exception, timeout: float) -> ServerNoAnswer:
    # urllib only wraps what goes wrong while connecting: a server that takes
    # the request and then goes quiet comes out as a bare "timed out"
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    if isinstance(reason, TimeoutError):
        return ServerNoAnswer(f"No answer from {url} within {timeout:g} seconds")
    return ServerNoAnswer(f"Request failed for {url}: {reason or type(reason).__name__}")


def _request_text(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 120.0,
) -> str:
    data = None
    headers = {
        "Accept": "application/json, text/event-stream",
        "User-Agent": "glass-skull/0.7",
    }

    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body[:1000]}") from exc
    except (OSError, http.client.HTTPException) as exc:
        raise _no_answer(url, exc, timeout) from exc


def _request_bytes(
    method: str,
    url: str,
    timeout: float = 120.0,
) -> bytes:
    headers = {
        "Accept": "application/octet-stream",
        "User-Agent": "glass-skull/0.7",
    }
    req = urllib.request.Request(url, headers=headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body[:1000]}") from exc
    except (OSError, http.client.HTTPException) as exc:
        raise _no_answer(url, exc, timeout) from exc


def _request_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    body = _request_text(method, url, payload=payload, timeout=timeout)
    if not body.strip():
        return {}

    try:
        return json.loads(body)
    except json.JSONDecodeError as exc:
        # llama.cpp should respect stream=false, but if something upstream returns SSE,
        # don't make the whole app faceplant with a useless JSON error.
        if "data:" in body:
            return {"_sse_text": body}
        raise RuntimeError(f"Invalid JSON from {url}: {exc}\nBody preview:\n{body[:1000]}") from exc


def _content_from_message_content(content: Any) -> str:
    if content is None:
        return ""

    if isinstance(content, str):
        return content

    # OpenAI-ish multimodal/content-part style:
    # [{"type":"text","text":"hello"}]
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
        return "".join(parts)

    return str(content)


def _extract_content(obj: Any) -> str:
    """Extract generated text from OpenAI, llama.cpp, legacy, and SSE-like shapes."""

    if obj is None:
        return ""

    if isinstance(obj, str):
        return obj

    if not isinstance(obj, dict):
        return str(obj)

    # Non-stream JSON response variants.
    for key in ("response", "content", "text", "generated_text", "completion"):
        value = obj.get(key)
        if isinstance(value, str) and value:
            return value

    choices = obj.get("choices")
    if isinstance(choices, list) and choices:
        collected = []

        for choice in choices:
            if not isinstance(choice, dict):
                continue

            message = choice.get("message")
            if isinstance(message, dict):
                content = _content_from_message_content(message.get("content"))
                if content:
                    collected.append(content)

            delta = choice.get("delta")
            if isinstance(delta, dict):
                content = _content_from_message_content(delta.get("content"))
                if content:
                    collected.append(content)

            for key in ("content", "text"):
                content = _content_from_message_content(choice.get(key))
                if content:
                    collected.append(content)

        if collected:
            return "".join(collected)

    # SSE fallback packed into _sse_text by _request_json.
    sse_text = obj.get("_sse_text")
    if isinstance(sse_text, str):
        return _extract_sse_content(sse_text)

    # Some APIs nest the real payload.
    for key in ("data", "result", "output"):
        nested = obj.get(key)
        if nested:
            content = _extract_content(nested)
            if content:
                return content

    err = obj.get("error")
    if err:
        raise RuntimeError(f"llama.cpp returned an error payload: {err}")

    return ""


def _strip_reasoning(text: str) -> str:
    text = re.sub(r"(?is)<think\b[^>]*>.*?(?:</think>|$)\s*", "", text)
    text = re.sub(r"(?is)<thinking\b[^>]*>.*?(?:</thinking>|$)\s*", "", text)
    text = re.sub(
        r"(?ims)\n+\s*(reasoning|analysis|chain[- ]of[- ]thought|thought process)\s*:\s*.*\Z",
        "",
        text,
    )
    return text.strip()


def _extract_sse_content(text: str) -> str:
    chunks = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line.startswith("data:"):
            continue

        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue

        try:
            obj = json.loads(data)
        except json.JSONDecodeError:
            continue

        content = _extract_content(obj)
        if content:
            chunks.append(content)

    return "".join(chunks)


def _json_shape(value: Any) -> str:
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    return type(value).__name__


def _request_json_object(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 120.0,
    context: str = "llama.cpp request",
) -> dict[str, Any]:
    try:
        result = _request_json(method, url, payload=payload, timeout=timeout)
    except ServerNoAnswer as exc:
        raise ServerNoAnswer(f"{context} failed: {exc}") from exc
    except RuntimeError as exc:
        raise RuntimeError(f"{context} failed: {exc}") from exc
    except Exception as exc:
        raise RuntimeError(f"{context} failed: {exc}") from exc

    if not isinstance(result, dict):
        raise RuntimeError(f"{context} returned JSON {_json_shape(result)}, expected object")

    if result.get("error"):
        raise RuntimeError(f"{context} returned error: {result['error']}")

    return result


RequestObserver = Callable[[dict[str, Any]], None]


def normalize_tokenize_response(response: dict[str, Any]) -> list[dict[str, Any]]:
    tokens = response.get("tokens")
    if not isinstance(tokens, list):
        raise RuntimeError("llama.cpp tokenize request returned invalid shape: field 'tokens' is not an array")

    rows: list[dict[str, Any]] = []
    for index, token in enumerate(tokens):
        token_id: int | None = None
        piece = ""
        piece_bytes: list[int] = []

        if isinstance(token, dict):
            try:
                token_id = int(token.get("id"))
            except (TypeError, ValueError):
                token_id = None
            raw_piece = token.get("piece")
            if isinstance(raw_piece, str):
                piece = raw_piece
            elif isinstance(raw_piece, list):
                for item in raw_piece:
                    try:
                        piece_bytes.append(int(item))
                    except (TypeError, ValueError):
                        continue
            elif raw_piece is not None:
                piece = str(raw_piece)
        else:
            try:
                token_id = int(token)
            except (TypeError, ValueError):
                token_id = None

        piece_display = piece if piece else (f"bytes[{', '.join(str(item) for item in piece_bytes)}]" if piece_bytes else "")
        rows.append({
            "index": index,
            "id": token_id,
            "piece": piece,
            "piece_bytes": piece_bytes,
            "piece_display": piece_display,
        })
    return rows


def tokenize_content(
    base_url: str,
    content: str,
    *,
    model_alias: str | None = None,
    add_special: bool = False,
    parse_special: bool = True,
    with_pieces: bool = True,
    timeout: float = 120.0,
) -> dict[str, Any]:
    payload = {
        "content": str(content),
        "add_special": bool(add_special),
        "parse_special": bool(parse_special),
        "with_pieces": bool(with_pieces),
    }
    if model_alias is not None:
        model_id = _resolve_model_id(base_url, model_alias)
        if model_id:
            payload["model"] = model_id
    result = _request_json_object(
        "POST",
        _join_url(base_url, "/tokenize"),
        payload=payload,
        timeout=timeout,
        context="llama.cpp tokenize request",
    )
    return {**result, "token_rows": normalize_tokenize_response(result)}


def _observe_request(
    request_observer: RequestObserver | None,
    *,
    method: str,
    base_url: str,
    endpoint: str,
    url: str,
    payload: dict[str, Any],
) -> None:
    if request_observer is None:
        return
    request_observer({
        "method": method,
        "base_url": normalize_base_url(base_url),
        "endpoint": endpoint,
        "url": url,
        "payload": json.loads(json.dumps(payload)),
    })


def per_request_steering_supported(glass_info: dict[str, Any] | None) -> bool:
    if not isinstance(glass_info, dict):
        return False
    capabilities = glass_info.get("capabilities")
    if not isinstance(capabilities, dict):
        return False
    steering = capabilities.get("steering")
    if not isinstance(steering, dict):
        return False
    per_request = steering.get("per_request")
    return isinstance(per_request, dict) and per_request.get("supported") is True


def _contract_mentions_direct_activation(section: dict[str, Any]) -> bool:
    text = json.dumps(section, sort_keys=True).lower()
    return "glass_skull.direct_activation_steering" in text or "direct_activation_steering" in text


def _direct_activation_hook_contract_supported(section: dict[str, Any]) -> bool:
    if section.get("supported") is not True:
        return False
    if section.get("mechanism") != "hook_level_activation_delta":
        return False
    if not _contract_mentions_direct_activation(section):
        return False

    map_identity = section.get("map_identity")
    if not isinstance(map_identity, dict):
        return False
    required_identity = {
        "node_id_format": "L<layer>-N<node>",
        "layer_base": 0,
        "activation_space": "same tensor used by Activation Map",
        "node_axis": "embedding/channel dimension",
    }
    for key, expected in required_identity.items():
        if map_identity.get(key) != expected:
            return False

    token_scope = section.get("token_scope")
    if not isinstance(token_scope, dict):
        return False
    if not all(token_scope.get(scope) is True for scope in ("all", "prompt", "generated")):
        return False

    return section.get("multiple_targets") is True


def direct_activation_steering_status(glass_info: dict[str, Any] | None) -> dict[str, str]:
    if not isinstance(glass_info, dict) or not glass_info:
        return {
            "status": "unsupported",
            "label": "Unsupported",
            "message": "This llama.cpp server does not advertise Glass Skull direct activation steering.",
        }

    capabilities = glass_info.get("capabilities")
    if not isinstance(capabilities, dict):
        return {
            "status": "unsupported",
            "label": "Unsupported",
            "message": "This llama.cpp server exposes Glass Skull info without capability metadata.",
        }

    candidates: list[tuple[dict[str, Any], bool]] = []
    for key in ("direct_activation_steering", "activation_steering", "direct_activation"):
        section = capabilities.get(key)
        if isinstance(section, dict):
            candidates.append((section, True))

    steering = capabilities.get("steering")
    if isinstance(steering, dict):
        for key in ("direct_activation_steering", "direct_activation", "activation_steering"):
            section = steering.get(key)
            if isinstance(section, dict):
                candidates.append((section, True))
        per_request = steering.get("per_request")
        if isinstance(per_request, dict):
            candidates.append((per_request, False))

    for section, _direct_named in candidates:
        if _direct_activation_hook_contract_supported(section):
            return {
                "status": "supported",
                "label": "Hook-level Supported",
                "message": "This llama.cpp server advertises hook-level direct activation steering for Activation Map node IDs.",
            }

    for section, direct_named in candidates:
        if direct_named or _contract_mentions_direct_activation(section):
            if section.get("mechanism") and section.get("mechanism") != "hook_level_activation_delta":
                reason = "Direct activation steering is advertised but its mechanism is not hook-level activation delta."
            elif section.get("supported") is True and _contract_mentions_direct_activation(section):
                reason = "Direct activation steering is advertised but not hook-level surgical support."
            else:
                reason = str(section.get("reason") or "Direct activation steering is advertised but not fully supported.")
            return {"status": "partial", "label": "Partial", "message": reason}

    if per_request_steering_supported(glass_info):
        return {
            "status": "partial",
            "label": "Partial",
            "message": "This llama.cpp server advertises only the legacy steering contract, not direct activation steering.",
        }

    return {
        "status": "unsupported",
        "label": "Unsupported",
        "message": "This llama.cpp server does not advertise direct activation steering support.",
    }


def direct_activation_steering_supported(glass_info: dict[str, Any] | None) -> bool:
    return direct_activation_steering_status(glass_info)["status"] == "supported"


def activation_patch_supported(glass_info: dict[str, Any] | None) -> bool:
    if not isinstance(glass_info, dict):
        return False
    capabilities = glass_info.get("capabilities")
    if not isinstance(capabilities, dict):
        return False
    for key in ("activation_patch", "activation_patching", "patching"):
        patching = capabilities.get(key)
        if not isinstance(patching, dict):
            continue
        if patching.get("supported") is True:
            return True
        per_request = patching.get("per_request")
        if isinstance(per_request, dict) and per_request.get("supported") is True:
            return True
    return False


def trace_vectors_supported(glass_info: dict[str, Any] | None) -> bool:
    if not isinstance(glass_info, dict):
        return False
    capabilities = glass_info.get("capabilities")
    if not isinstance(capabilities, dict):
        return False
    trace = capabilities.get("trace")
    if not isinstance(trace, dict):
        return False
    for key in ("layer_inputs", "activations"):
        section = trace.get(key)
        if isinstance(section, dict) and section.get("supported") is True and section.get("vectors") is True:
            return True
    return False


def activation_patch_diagnostic(glass_info: dict[str, Any] | None) -> str:
    if activation_patch_supported(glass_info):
        return "This llama.cpp server advertises per-request activation patch support."
    if not isinstance(glass_info, dict) or not glass_info:
        return "This llama.cpp server does not advertise Glass Skull activation patch capabilities."
    capabilities = glass_info.get("capabilities") if isinstance(glass_info.get("capabilities"), dict) else {}
    for key in ("activation_patch", "activation_patching", "patching"):
        patching = capabilities.get(key)
        if isinstance(patching, dict):
            reason = patching.get("reason")
            per_request = patching.get("per_request")
            if isinstance(per_request, dict):
                reason = per_request.get("reason") or reason
            return str(reason or "Activation patch capability is present but not marked supported.")
    return "This llama.cpp server does not advertise activation patching; recipe save/load and baseline comparison are available only."


def jacobian_lens_supported(glass_info: dict[str, Any] | None) -> bool:
    if not isinstance(glass_info, dict):
        return False
    capabilities = glass_info.get("capabilities")
    if not isinstance(capabilities, dict):
        return False
    lens = capabilities.get("jacobian_lens")
    return isinstance(lens, dict) and lens.get("supported") is True


def jacobian_lens_fit_supported(glass_info: dict[str, Any] | None) -> bool:
    if not jacobian_lens_supported(glass_info):
        return False
    lens = glass_info["capabilities"]["jacobian_lens"]  # type: ignore[index]
    fit = lens.get("fit")
    return isinstance(fit, dict) and fit.get("supported") is True


def final_residual_layer_id(glass_info: dict[str, Any] | None) -> int | None:
    """Pseudo-layer index of the residual entering the final norm, when the
    server advertises it (lens fit target; also traceable like any layer)."""
    if not jacobian_lens_supported(glass_info):
        return None
    lens = glass_info["capabilities"]["jacobian_lens"]  # type: ignore[index]
    value = lens.get("final_residual_layer_id")
    return int(value) if isinstance(value, (int, float)) else None


def steering_project_out_supported(glass_info: dict[str, Any] | None) -> bool:
    if not isinstance(glass_info, dict):
        return False
    capabilities = glass_info.get("capabilities")
    if not isinstance(capabilities, dict):
        return False
    steering = capabilities.get("direct_activation_steering")
    if not isinstance(steering, dict):
        return False
    project_out = steering.get("project_out")
    return isinstance(project_out, dict) and project_out.get("supported") is True


def _coerce_layers(layers: list[int] | None) -> list[int] | None:
    if layers is None:
        return None
    if isinstance(layers, (str, bytes)):
        raise ValueError("layers must be a list of integers")
    return [int(layer) for layer in layers]


def _coerce_streams(streams: list[str] | None) -> list[str] | None:
    if streams is None:
        return None
    if isinstance(streams, (str, bytes)):
        raise ValueError("streams must be a list of stream names")
    return [str(stream).strip() for stream in streams if str(stream).strip()]


def _glass_trace_payload(
    prompt: str,
    model_alias: str | None = None,
    layers: list[int] | None = None,
    streams: list[str] | None = None,
    max_new_tokens: int | None = None,
    top_k: int | None = None,
    with_pieces: bool | None = None,
    include_vectors: bool | None = True,
    lens: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"prompt": prompt}

    if model_alias:
        payload["model"] = str(model_alias).strip()
        payload["model_alias"] = str(model_alias).strip()
    if layers is not None:
        payload["layers"] = _coerce_layers(layers)
    if streams is not None:
        payload["streams"] = _coerce_streams(streams)
    if max_new_tokens is not None:
        payload["max_new_tokens"] = int(max_new_tokens)
        payload["max_tokens"] = int(max_new_tokens)
    if top_k is not None:
        payload["top_k"] = int(top_k)
    if with_pieces is not None:
        payload["with_pieces"] = bool(with_pieces)
    if include_vectors is not None:
        payload["include_vectors"] = bool(include_vectors)
    if lens is not None:
        payload["lens"] = dict(lens)
    payload["capture"] = {
        "prompt_tokens": True,
        "layer_inputs": bool(layers is not None or streams is not None),
        "next_token_logits": False,
    }

    return payload


def _validate_trace_response(result: dict[str, Any], context: str) -> None:
    list_fields = ("tokens", "trace_layers")
    for field in list_fields:
        if field in result and not isinstance(result[field], list):
            raise RuntimeError(
                f"{context} returned invalid shape: field {field!r} is "
                f"{_json_shape(result[field])}, expected array"
            )

    text_fields = ("content", "completion", "generated_text", "text")
    for field in text_fields:
        if field in result and result[field] is not None and not isinstance(result[field], str):
            raise RuntimeError(
                f"{context} returned invalid shape: field {field!r} is "
                f"{_json_shape(result[field])}, expected string"
            )

    activations = result.get("activations")
    if activations is not None and not isinstance(activations, (dict, list)):
        raise RuntimeError(
            f"{context} returned invalid shape: field 'activations' is "
            f"{_json_shape(activations)}, expected object or array"
        )

    layer_norms = result.get("layer_norms")
    if layer_norms is not None and not isinstance(layer_norms, list):
        raise RuntimeError(
            f"{context} returned invalid shape: field 'layer_norms' is "
            f"{_json_shape(layer_norms)}, expected array"
        )

    layer_inputs = result.get("layer_inputs")
    if layer_inputs is not None and not isinstance(layer_inputs, list):
        raise RuntimeError(
            f"{context} returned invalid shape: field 'layer_inputs' is "
            f"{_json_shape(layer_inputs)}, expected array"
        )

    logits = result.get("logits")
    if logits is not None and not isinstance(logits, (dict, list)):
        raise RuntimeError(
            f"{context} returned invalid shape: field 'logits' is "
            f"{_json_shape(logits)}, expected object or array"
        )

    prompt = result.get("prompt")
    if prompt is not None:
        if not isinstance(prompt, dict):
            raise RuntimeError(
                f"{context} returned invalid shape: field 'prompt' is "
                f"{_json_shape(prompt)}, expected object"
            )
        traces = prompt.get("traces")
        if traces is not None:
            if not isinstance(traces, list):
                raise RuntimeError(
                    f"{context} returned invalid shape: field 'prompt.traces' is "
                    f"{_json_shape(traces)}, expected array"
                )
            for index, trace in enumerate(traces):
                if not isinstance(trace, dict):
                    raise RuntimeError(
                        f"{context} returned invalid shape: field 'prompt.traces[{index}]' is "
                        f"{_json_shape(trace)}, expected object"
                    )
                tokens = trace.get("tokens")
                if tokens is not None and not isinstance(tokens, list):
                    raise RuntimeError(
                        f"{context} returned invalid shape: field 'prompt.traces[{index}].tokens' is "
                        f"{_json_shape(tokens)}, expected array"
                    )
                pieces = trace.get("pieces")
                if pieces is not None and not isinstance(pieces, list):
                    raise RuntimeError(
                        f"{context} returned invalid shape: field 'prompt.traces[{index}].pieces' is "
                        f"{_json_shape(pieces)}, expected array"
                    )


def check_server(base_url: str, timeout: float = 3.0, model_alias: str | None = None) -> LlamaServerStatus:
    base_url = normalize_base_url(base_url)
    start = time.perf_counter()
    models: list[str] = []
    model_items: list[dict[str, Any]] = []
    glass_available = False
    glass_info: dict[str, Any] = {}

    try:
        model_payload = _request_json("GET", _join_url(base_url, "/v1/models"), timeout=timeout)
        latency_ms = (time.perf_counter() - start) * 1000

        for item in model_payload.get("data", []):
            if isinstance(item, dict):
                model_items.append(item)
            else:
                continue
            model_id = item.get("id") or item.get("model")
            if model_id:
                models.append(str(model_id))

    except Exception as exc:
        return LlamaServerStatus(
            url=base_url,
            online=False,
            latency_ms=None,
            models=[],
            glass_available=False,
            glass_info={},
            steering_supported=False,
            direct_activation_steering_status=direct_activation_steering_status({}),
            activation_patch_supported=False,
            error=str(exc),
        )

    try:
        glass_model = _resolve_model_id(base_url, model_alias)
        glass_info = get_glass_info(base_url, model_alias=glass_model, timeout=timeout)
        glass_available = True
    except Exception:
        glass_info = {}
        glass_available = False

    return LlamaServerStatus(
        url=base_url,
        online=True,
        latency_ms=latency_ms,
        models=models,
        glass_available=glass_available,
        glass_info=glass_info,
        steering_supported=direct_activation_steering_supported(glass_info),
        direct_activation_steering_status=direct_activation_steering_status(glass_info),
        activation_patch_supported=activation_patch_supported(glass_info),
        error=None,
        model_items=model_items,
    )


def get_glass_info(base_url: str, model_alias: str | None = None, timeout: float = 5.0) -> dict[str, Any]:
    """Read Glass Skull model metadata from a patched llama.cpp server."""

    url = _join_url(base_url, "/glass-skull/info")
    if model_alias:
        url = _append_query(url, {"model": str(model_alias).strip()})
    return _request_json_object(
        "GET",
        url,
        timeout=timeout,
        context="Glass Skull info request",
    )


def apply_chat_template(
    base_url: str,
    prompt: str,
    system_prompt: str | None = None,
    model_alias: str | None = None,
    timeout: float = 30.0,
) -> str:
    """Render a user prompt through the server's chat template exactly the way
    chat_completion() will run it (same system prompt, same reasoning-off
    template kwargs). Returns "" when the endpoint is unavailable so callers
    can fall back to the raw prompt."""
    base_url = normalize_base_url(base_url)
    messages = [
        {"role": "system", "content": system_prompt or LOCAL_DIRECT_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    payload: dict[str, Any] = {"messages": messages, **REASONING_OFF_PARAMS}
    model_id = _resolve_model_id(base_url, model_alias)
    if model_id:
        payload["model"] = model_id
    try:
        result = _request_json(
            "POST",
            _join_url(base_url, "/apply-template"),
            payload=payload,
            timeout=timeout,
        )
    except Exception:
        return ""
    rendered = result.get("prompt") if isinstance(result, dict) else None
    return str(rendered) if isinstance(rendered, str) and rendered.strip() else ""


def apply_chat_template_messages(
    base_url: str,
    messages: list[dict[str, str]],
    system_prompt: str | None = None,
    model_alias: str | None = None,
    timeout: float = 30.0,
) -> str:
    """Render a full conversation through the server's chat template with the
    same system prompt and reasoning-off kwargs as chat_completion(). Returns
    "" when the endpoint is unavailable."""
    base_url = normalize_base_url(base_url)
    rendered_messages = [{"role": "system", "content": system_prompt or LOCAL_DIRECT_SYSTEM_PROMPT}]
    rendered_messages.extend(
        {"role": str(m.get("role") or "user"), "content": str(m.get("content") or "")}
        for m in messages
        if m.get("role") != "system"
    )
    payload: dict[str, Any] = {"messages": rendered_messages, **REASONING_OFF_PARAMS}
    model_id = _resolve_model_id(base_url, model_alias)
    if model_id:
        payload["model"] = model_id
    try:
        result = _request_json(
            "POST",
            _join_url(base_url, "/apply-template"),
            payload=payload,
            timeout=timeout,
        )
    except Exception:
        return ""
    rendered = result.get("prompt") if isinstance(result, dict) else None
    return str(rendered) if isinstance(rendered, str) and rendered.strip() else ""


def trace_glass_prompt(
    base_url: str,
    prompt: str,
    model_alias: str | None = None,
    layers: list[int] | None = None,
    streams: list[str] | None = None,
    max_new_tokens: int | None = None,
    top_k: int | None = None,
    with_pieces: bool | None = None,
    include_vectors: bool | None = True,
    lens: dict[str, Any] | None = None,
    timeout: float = 300.0,
) -> dict[str, Any]:
    """Request a local llama.cpp trace payload.

    The endpoint returns local llama.cpp trace data when the managed Glass Skull
    patch is present. It may return token-only diagnostics when activation
    capture is unavailable.
    """

    payload = _glass_trace_payload(
        prompt=prompt,
        model_alias=model_alias,
        layers=layers,
        streams=streams,
        max_new_tokens=max_new_tokens,
        top_k=top_k,
        with_pieces=with_pieces,
        include_vectors=include_vectors,
        lens=lens,
    )
    result = _request_json_object(
        "POST",
        _join_url(base_url, "/glass-skull/trace"),
        payload=payload,
        timeout=timeout,
        context="Glass Skull trace request",
    )
    if result.get("supported") is False:
        reason = result.get("reason") or result.get("error") or "server reported trace unsupported"
        raise RuntimeError(str(reason))
    _validate_trace_response(result, "Glass Skull trace request")
    return result


def _lens_url(base_url: str, path: str, model_alias: str | None) -> str:
    url = _join_url(base_url, path)
    if model_alias:
        url = _append_query(url, {"model": str(model_alias).strip()})
    return url


def get_lens_status(base_url: str, model_alias: str | None = None, timeout: float = 10.0) -> dict[str, Any]:
    return _request_json_object(
        "GET",
        _lens_url(base_url, "/glass-skull/lens", model_alias),
        timeout=timeout,
        context="Jacobian lens status request",
    )


def attach_lens(base_url: str, lens_path: str, model_alias: str | None = None, timeout: float = 60.0) -> dict[str, Any]:
    payload: dict[str, Any] = {"path": str(lens_path)}
    if model_alias:
        payload["model"] = str(model_alias).strip()
    return _request_json_object(
        "POST",
        _lens_url(base_url, "/glass-skull/lens", model_alias),
        payload=payload,
        timeout=timeout,
        context="Jacobian lens attach request",
    )


def detach_lens(base_url: str, model_alias: str | None = None, timeout: float = 30.0) -> dict[str, Any]:
    return _request_json_object(
        "DELETE",
        _lens_url(base_url, "/glass-skull/lens", model_alias),
        timeout=timeout,
        context="Jacobian lens detach request",
    )


def lens_direction(
    base_url: str,
    layer: int,
    token_id: int,
    unit: bool = True,
    model_alias: str | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Lens direction v_t = J_l^T (gamma * W_U[t]) in layer-l residual space."""
    payload: dict[str, Any] = {"layer": int(layer), "token_id": int(token_id), "unit": bool(unit)}
    if model_alias:
        payload["model"] = str(model_alias).strip()
    return _request_json_object(
        "POST",
        _lens_url(base_url, "/glass-skull/lens/direction", model_alias),
        payload=payload,
        timeout=timeout,
        context="Jacobian lens direction request",
    )


def lens_readout(
    base_url: str,
    layer: int,
    vectors: list[list[float]],
    top_k: int = 5,
    model_alias: str | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Read arbitrary residual-space vectors through the lens + model head."""
    payload: dict[str, Any] = {"layer": int(layer), "vectors": vectors, "top_k": int(top_k)}
    if model_alias:
        payload["model"] = str(model_alias).strip()
    return _request_json_object(
        "POST",
        _lens_url(base_url, "/glass-skull/lens/readout", model_alias),
        payload=payload,
        timeout=timeout,
        context="Jacobian lens readout request",
    )


def lens_fit_begin(
    base_url: str,
    layers: list[int],
    skip_first: int = 16,
    max_positions: int = 128,
    accum_dtype: str = "f32",
    model_alias: str | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "op": "begin",
        "layers": _coerce_layers(layers),
        "skip_first": int(skip_first),
        "max_positions": int(max_positions),
        "accum_dtype": str(accum_dtype),
    }
    if model_alias:
        payload["model"] = str(model_alias).strip()
    return _request_json_object(
        "POST",
        _lens_url(base_url, "/glass-skull/lens/fit", model_alias),
        payload=payload,
        timeout=timeout,
        context="Jacobian lens fit begin",
    )


def lens_fit_accumulate(
    base_url: str,
    session_id: str,
    prompt: str,
    model_alias: str | None = None,
    timeout: float = 600.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"op": "accumulate", "session_id": str(session_id), "prompt": str(prompt)}
    if model_alias:
        payload["model"] = str(model_alias).strip()
    return _request_json_object(
        "POST",
        _lens_url(base_url, "/glass-skull/lens/fit", model_alias),
        payload=payload,
        timeout=timeout,
        context="Jacobian lens fit accumulate",
    )


def lens_fit_finalize(
    base_url: str,
    session_id: str,
    model_alias: str | None = None,
    timeout: float = 300.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"op": "finalize", "session_id": str(session_id)}
    if model_alias:
        payload["model"] = str(model_alias).strip()
    return _request_json_object(
        "POST",
        _lens_url(base_url, "/glass-skull/lens/fit", model_alias),
        payload=payload,
        timeout=timeout,
        context="Jacobian lens fit finalize",
    )


def lens_fit_abort(
    base_url: str,
    session_id: str | None = None,
    model_alias: str | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"op": "abort"}
    if session_id:
        payload["session_id"] = str(session_id)
    if model_alias:
        payload["model"] = str(model_alias).strip()
    return _request_json_object(
        "POST",
        _lens_url(base_url, "/glass-skull/lens/fit", model_alias),
        payload=payload,
        timeout=timeout,
        context="Jacobian lens fit abort",
    )


def lens_fit_matrix(
    base_url: str,
    session_id: str,
    layer: int,
    kind: str,
    model_alias: str | None = None,
    timeout: float = 300.0,
):
    """Fetch one accumulated [d, d] f32 matrix (gram|cross) as a numpy array."""
    import numpy as np

    if kind not in ("gram", "cross"):
        raise ValueError(f"Unknown fit matrix kind: {kind!r}")
    url = _append_query(
        _join_url(base_url, "/glass-skull/lens/fit/matrix"),
        {"session_id": str(session_id), "layer": str(int(layer)), "kind": kind},
    )
    if model_alias:
        url = _append_query(url, {"model": str(model_alias).strip()})
    raw = _request_bytes("GET", url, timeout=timeout)
    values = np.frombuffer(raw, dtype=np.float32)
    d = int(len(values) ** 0.5)
    if d * d != len(values):
        raise RuntimeError(f"Fit matrix response is not square: {len(values)} floats")
    return values.reshape(d, d).copy()


def list_model_items(base_url: str, timeout: float = 5.0) -> list[dict[str, Any]]:
    payload = _request_json("GET", _join_url(base_url, "/v1/models"), timeout=timeout)
    data = payload.get("data", [])
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    return []


def _model_items(base_url: str) -> list[dict[str, Any]]:
    try:
        return list_model_items(base_url)
    except Exception:
        pass
    return []


def _model_id(item: dict[str, Any]) -> str | None:
    model_id = item.get("id") or item.get("model")
    return str(model_id) if model_id else None


def _first_model_id(base_url: str) -> str | None:
    items = _model_items(base_url)
    return select_router_model_id(items)


def _resolve_model_id(base_url: str, model_alias: str | None) -> str | None:
    alias = (model_alias or "").strip()
    if not alias or alias.lower() in {"local", "default"}:
        return _first_model_id(base_url)

    return alias


def _activation_patch_inner_payload(activation_patch: dict[str, Any]) -> dict[str, Any]:
    glass = activation_patch.get("glass_skull") if isinstance(activation_patch.get("glass_skull"), dict) else None
    if glass and isinstance(glass.get("activation_patch"), dict):
        return glass["activation_patch"]
    return activation_patch


def chat_completion(
    base_url: str,
    prompt: str,
    max_new_tokens: int = 80,
    temperature: float = 0.8,
    system_prompt: str | None = None,
    messages: list[dict[str, str]] | None = None,
    model_alias: str | None = None,
    direct_activation_steering: dict[str, Any] | None = None,
    direct_activation_steering_supported: bool = False,
    activation_patch: dict[str, Any] | None = None,
    activation_patch_supported: bool = False,
    timeout: float = 300.0,
    request_observer: RequestObserver | None = None,
) -> str:
    base_url = normalize_base_url(base_url)

    if direct_activation_steering is not None and not direct_activation_steering_supported:
        raise RuntimeError("This llama.cpp server does not advertise direct activation steering support.")
    if activation_patch is not None and not activation_patch_supported:
        raise RuntimeError("This llama.cpp server does not advertise per-request activation patch support.")

    system_parts = [LOCAL_DIRECT_SYSTEM_PROMPT]
    if system_prompt:
        system_parts.append(system_prompt.strip())
    chat_messages = [{"role": "system", "content": "\n\n".join(part for part in system_parts if part)}]
    for message in messages or []:
        role = str(message.get("role", "")).strip()
        content = str(message.get("content", "")).strip()
        if role in {"user", "assistant"} and content:
            chat_messages.append({"role": role, "content": content})
    if not chat_messages or chat_messages[-1].get("role") != "user" or chat_messages[-1].get("content") != prompt:
        chat_messages.append({"role": "user", "content": prompt})

    payload: dict[str, Any] = {
        "messages": chat_messages,
        "max_tokens": int(max_new_tokens),
        "temperature": float(temperature),
        "stream": False,
        **REASONING_OFF_PARAMS,
    }

    # llama.cpp direct servers often work without "model". Routers usually need
    # an explicit model/alias, so prefer the configured local alias when present.
    model_id = _resolve_model_id(base_url, model_alias)
    if model_id:
        payload["model"] = model_id
    if direct_activation_steering is not None:
        payload.setdefault("glass_skull", {})["direct_activation_steering"] = direct_activation_steering
        payload.setdefault("metadata", {}).setdefault("glass_skull", {})["direct_activation_steering"] = direct_activation_steering
    if activation_patch is not None:
        activation_patch_payload = _activation_patch_inner_payload(activation_patch)
        payload.setdefault("glass_skull", {})["activation_patch"] = activation_patch_payload
        payload.setdefault("metadata", {}).setdefault("glass_skull", {})["activation_patch"] = activation_patch_payload

    # Primary OpenAI-compatible chat endpoint.
    chat_endpoint = "/v1/chat/completions"
    chat_url = _join_url(base_url, chat_endpoint)
    _observe_request(
        request_observer,
        method="POST",
        base_url=base_url,
        endpoint=chat_endpoint,
        url=chat_url,
        payload=payload,
    )
    result = _request_json(
        "POST",
        chat_url,
        payload=payload,
        timeout=timeout,
    )
    content = _strip_reasoning(_extract_content(result))

    # Fallback to legacy llama.cpp /completion if chat returns empty.
    if not content.strip():
        history_lines = []
        for message in chat_messages:
            role = message["role"].title()
            history_lines.append(f"{role}: {message['content']}")
        legacy_prompt = "\n\n".join(history_lines) + "\n\nAssistant:"
        legacy_payload = {
            "prompt": legacy_prompt,
            "n_predict": int(max_new_tokens),
            "temperature": float(temperature),
            "stream": False,
            **REASONING_OFF_PARAMS,
        }
        if model_id:
            legacy_payload["model"] = model_id
        if direct_activation_steering is not None:
            legacy_payload.setdefault("glass_skull", {})["direct_activation_steering"] = direct_activation_steering
            legacy_payload.setdefault("metadata", {}).setdefault("glass_skull", {})["direct_activation_steering"] = direct_activation_steering
        if activation_patch is not None:
            legacy_payload.setdefault("glass_skull", {})["activation_patch"] = _activation_patch_inner_payload(activation_patch)
        legacy_endpoint = "/completion"
        legacy_url = _join_url(base_url, legacy_endpoint)
        _observe_request(
            request_observer,
            method="POST",
            base_url=base_url,
            endpoint=legacy_endpoint,
            url=legacy_url,
            payload=legacy_payload,
        )
        legacy_result = _request_json(
            "POST",
            legacy_url,
            payload=legacy_payload,
            timeout=timeout,
        )
        content = _strip_reasoning(_extract_content(legacy_result))

    if not content.strip():
        raise EmptyReply(
            "llama.cpp returned no assistant text. "
            "The server generated something in the terminal, but the HTTP response body did not contain a recognized text field."
        )

    return content


def trace_summary(
    base_url: str,
    prompt: str,
    layers: list[int] | None = None,
    streams: list[str] | None = None,
    top_k: int = 32,
    timeout: float = 120.0,
) -> dict[str, Any]:
    return trace_glass_prompt(
        base_url,
        prompt,
        layers=layers,
        streams=streams,
        top_k=top_k,
        timeout=timeout,
    )
