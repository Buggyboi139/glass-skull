"""Local benchmark runner for the Chat tab.

Scans the repo `tests/` folder for downloadable benchmark files (.json,
.jsonl, .csv) whose rows carry a question and a reference answer, runs them
through `chat_completion` (optionally steered by the active graft), and
grades by normalized answer matching. This is intentionally a lightweight
local harness — benchmarks needing code execution or constraint verifiers
(LiveCodeBench, IFEval) are out of scope and simply won't parse as Q/A items.

Recognized fields per item (case/space-insensitive):
- question: question | prompt | input | problem | q
- answer:   answer | expected | target | correct_answer | answer_key |
            solution | output | a  (an integer answer with choices is
            treated as a choice index; one of the choices' own texts, as
            that choice)
- choices (optional): choices | options — rendered as A) B) C) ...
"""
from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path
from typing import Any, Callable

from .config import APP_DIR
from .llama_client import EmptyReply, chat_completion

QUESTION_KEYS = ("question", "prompt", "input", "problem", "q")
ANSWER_KEYS = ("answer", "expected", "target", "correct_answer", "answer_key", "solution", "output", "a")
CHOICE_KEYS = ("choices", "options")
BENCHMARK_SUFFIXES = (".json", ".jsonl", ".csv")

# One chat-tab click runs at most this many questions (temperature 0, one
# request per question); full public sets can be thousands of items and would
# block the UI for hours.
BENCHMARK_MAX_QUESTIONS = 50
BENCHMARK_MAX_NEW_TOKENS = 256

# parsed-items cache keyed by (path, mtime, size) so the picker does not
# re-parse multi-MB files on every Streamlit rerun
_ITEM_CACHE: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
_ITEM_CACHE_MAX = 32


def benchmark_dir() -> Path:
    """Repo tests/ folder by default; override for tests via env."""
    override = os.environ.get("GLASS_SKULL_BENCHMARK_DIR", "").strip()
    return Path(override).expanduser() if override else APP_DIR / "tests"


def _first_value(data: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in data and data[key] is not None and str(data[key]).strip() != "":
            return data[key]
    return None


def _coerce_item(obj: Any) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None
    data = {str(key).strip().lower().replace(" ", "_"): value for key, value in obj.items()}
    question = _first_value(data, QUESTION_KEYS)
    raw_answer = _first_value(data, ANSWER_KEYS)
    if question is None or raw_answer is None:
        return None
    choices = None
    for key in CHOICE_KEYS:
        if isinstance(data.get(key), list) and data[key]:
            choices = [str(choice) for choice in data[key]]
            break
    if choices and isinstance(raw_answer, int) and 0 <= raw_answer < len(choices):
        answer = chr(65 + raw_answer)
    else:
        answer = str(raw_answer).strip()
        text = _norm(answer)
        texts = [_norm(choice) for choice in choices or []]
        # with choices the model is asked for a letter, so the answer has to be one too
        if text in texts and text not in set(_choice_letters(texts)):
            answer = chr(65 + texts.index(text))
    item: dict[str, Any] = {"question": str(question).strip(), "answer": answer}
    if choices:
        item["choices"] = choices
    return item


def _items_from_payload(payload: Any) -> list[dict[str, Any]]:
    rows: list[Any] = []
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict):
        for key in ("questions", "items", "examples", "data", "rows"):
            if isinstance(payload.get(key), list):
                rows = payload[key]
                break
    items = [_coerce_item(row) for row in rows]
    return [item for item in items if item is not None]


def load_benchmark(path: str | Path) -> list[dict[str, Any]]:
    """Parse a benchmark file into normalized Q/A items (possibly empty)."""
    target = Path(path)
    stat = target.stat()
    key = (str(target), stat.st_mtime_ns, stat.st_size)
    if key in _ITEM_CACHE:
        return _ITEM_CACHE[key]
    suffix = target.suffix.lower()
    items: list[dict[str, Any]] = []
    if suffix == ".jsonl":
        for line in target.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                item = _coerce_item(json.loads(line))
            except json.JSONDecodeError:
                continue
            if item:
                items.append(item)
    elif suffix == ".json":
        try:
            items = _items_from_payload(json.loads(target.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            items = []
    elif suffix == ".csv":
        with target.open(newline="", encoding="utf-8") as handle:
            items = [item for item in (_coerce_item(row) for row in csv.DictReader(handle)) if item]
    while len(_ITEM_CACHE) >= _ITEM_CACHE_MAX:
        _ITEM_CACHE.pop(next(iter(_ITEM_CACHE)))
    _ITEM_CACHE[key] = items
    return items


def benchmark_title(name: str, items: int) -> str:
    label = "question" if items == 1 else "questions"
    return f"{name} ({items:,} {label})"


def list_benchmarks() -> list[dict[str, Any]]:
    """Benchmark files under the benchmark dir that parse to at least one
    Q/A item, sorted by relative name. Metadata-only files are skipped."""
    root = benchmark_dir()
    found = []
    if not root.is_dir():
        return found
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in BENCHMARK_SUFFIXES or not path.is_file():
            continue
        if "__pycache__" in path.parts:
            continue
        try:
            items = load_benchmark(path)
        except (OSError, UnicodeDecodeError):
            continue
        if items:
            name = str(path.relative_to(root))
            found.append({
                "path": str(path),
                "name": name,
                "title": benchmark_title(name, len(items)),
                "items": len(items),
            })
    return found


def render_question(item: dict[str, Any]) -> str:
    lines = [str(item.get("question") or "").strip()]
    choices = item.get("choices") or []
    if choices:
        lines.append("")
        for index, choice in enumerate(choices):
            lines.append(f"{chr(65 + index)}) {choice}")
        lines.append("")
        lines.append("Reply with only the letter of the correct choice.")
    else:
        lines.append("")
        lines.append("Reply with only the final answer.")
    return "\n".join(lines)


def _norm(text: Any) -> str:
    collapsed = re.sub(r"\s+", " ", str(text or "").strip().lower())
    return collapsed.strip(" .,:;!?\"'()")


def _choice_letters(choices: list[str]) -> str:
    return "".join(chr(97 + index) for index in range(min(len(choices), 26)))


def grade_response(response: str, answer: str, choices: list[str] | None = None) -> bool:
    """Normalized answer matching: standalone-letter extraction for multiple
    choice, whole-token match for short answers, containment otherwise."""
    resp = _norm(response)
    ans = _norm(answer)
    if not resp or not ans:
        return False
    if choices and len(ans) == 1 and ans.isalpha():
        # only letters that name a choice: "I think B" and "It's B" answer B
        match = re.search(rf"\b([{_choice_letters(choices)}])\b", resp)
        if match:
            return match.group(1) == ans
        index = ord(ans) - 97
        if 0 <= index < len(choices):
            return _norm(choices[index]) != "" and _norm(choices[index]) in resp
        return False
    if len(ans) <= 3:
        return re.search(rf"(?<![a-z0-9]){re.escape(ans)}(?![a-z0-9])", resp) is not None
    return ans in resp


def run_benchmark(
    base_url: str,
    items: list[dict[str, Any]],
    model_alias: str | None = None,
    steering_payload: dict[str, Any] | None = None,
    max_questions: int = BENCHMARK_MAX_QUESTIONS,
    max_new_tokens: int = BENCHMARK_MAX_NEW_TOKENS,
    progress: Callable[[str], None] | None = None,
    chat_fn: Callable[..., str] = chat_completion,
) -> dict[str, Any]:
    """Ask each question standalone at temperature 0, grade, return totals.
    Steering (when given) uses the same per-target-delta contract as chat."""
    note = progress or (lambda message: None)
    asked_items = items[: max_questions] if max_questions else list(items)
    results = []
    correct = 0
    for index, item in enumerate(asked_items):
        note(f"Question {index + 1}/{len(asked_items)}...")
        try:
            response = chat_fn(
                base_url,
                render_question(item),
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                model_alias=model_alias,
                direct_activation_steering=steering_payload,
                direct_activation_steering_supported=steering_payload is not None,
            )
        except EmptyReply:
            response = ""  # a wrong answer, not the end of the benchmark
        passed = grade_response(response, item["answer"], item.get("choices"))
        correct += int(passed)
        results.append({
            "question": item["question"],
            "answer": item["answer"],
            "response": response,
            "correct": passed,
        })
    return {
        "asked": len(asked_items),
        "total": len(items),
        "correct": correct,
        "score": correct / len(asked_items) if asked_items else 0.0,
        "results": results,
    }
