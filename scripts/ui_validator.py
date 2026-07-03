from __future__ import annotations

import argparse
import importlib.util
import re
import shutil
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


DEFAULT_APP_URL = "http://127.0.0.1:8501"
VALIDATOR_TEXT = "validator test"
VALIDATOR_PROMPT = "validator ping"
VALIDATOR_BATCH = "validator one\nvalidator two"
REPORT_TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S"

DESTRUCTIVE_LABEL_PATTERNS = (
    "delete",
    "clear",
    "overwrite",
    "remove",
    "reset",
    "erase",
    "purge",
    "trash",
    "drop",
    "new chat",
    "save tag",
    "save workspace",
    "save tab",
    "save as",
)

CRITICAL_PATTERNS = (
    "send",
    "run ",
    "batch",
    "navigation",
    "scroll",
    "save",
    "load",
    "render",
    "map",
)


@dataclass(frozen=True)
class ControlInventoryItem:
    control_type: str
    label: str
    locator: str = ""
    section: str = ""
    initial_value: str = ""
    disabled: bool = False

    def key(self) -> tuple[str, str, str, str]:
        return (
            self.control_type.strip().lower(),
            self.label.strip().lower(),
            self.section.strip().lower(),
            self.locator.strip(),
        )

    def to_markdown_row(self) -> str:
        return (
            f"| {_md_cell(self.section or 'Unknown')} "
            f"| {_md_cell(self.control_type)} "
            f"| {_md_cell(self.label or '(unlabeled)')} "
            f"| {_md_cell(self.initial_value)} "
            f"| {_md_cell(self.locator)} |"
        )


@dataclass(frozen=True)
class ActionResult:
    status: str
    control: str
    action: str
    section: str = ""
    expected_result: str = ""
    observed_result: str = ""
    error: str = ""
    screenshot: str = ""
    reason: str = ""
    duration_ms: float | None = None

    def normalized_status(self) -> str:
        status = self.status.strip().lower()
        if status in {"passed", "failed", "skipped", "warning"}:
            return status
        return "warning"


@dataclass(frozen=True)
class StallEvent:
    triggering_action: str
    duration_s: float
    screenshot: str = ""
    details: str = ""


@dataclass
class ValidationReport:
    app_url: str
    timestamp: str
    load_time_ms: float = 0.0
    initial_screenshot: str = ""
    controls: list[ControlInventoryItem] = field(default_factory=list)
    results: list[ActionResult] = field(default_factory=list)
    console_errors: list[str] = field(default_factory=list)
    page_errors: list[str] = field(default_factory=list)
    network_failures: list[str] = field(default_factory=list)
    stall_events: list[StallEvent] = field(default_factory=list)
    browser_available: bool = False
    automation_message: str = ""


def _md_cell(value: Any) -> str:
    text = str(value if value is not None else "")
    return text.replace("\n", " ").replace("|", "\\|").strip()


def _md_bullet(value: Any) -> str:
    text = str(value if value is not None else "").replace("\n", " ").strip()
    return text or "(none)"


def slugify(value: str, fallback: str = "item") -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip().lower()).strip("_")
    return slug[:80] or fallback


def default_report_path(repo_root: Path, timestamp: str | None = None) -> Path:
    stamp = timestamp or datetime.now().strftime(REPORT_TIMESTAMP_FORMAT)
    return repo_root / "data" / "reports" / f"ui_validation_{stamp}.md"


def status_counts(results: Iterable[ActionResult]) -> dict[str, int]:
    counts = {"passed": 0, "failed": 0, "skipped": 0, "warning": 0}
    for result in results:
        counts[result.normalized_status()] += 1
    return counts


def is_destructive_control(control: ControlInventoryItem) -> bool:
    label = f"{control.label} {control.control_type}".lower()
    return any(pattern in label for pattern in DESTRUCTIVE_LABEL_PATTERNS)


def is_critical_failure(result: ActionResult) -> bool:
    if result.normalized_status() != "failed":
        return False
    haystack = f"{result.control} {result.action} {result.section}".lower()
    return any(pattern in haystack for pattern in CRITICAL_PATTERNS)


def write_markdown_report(report: ValidationReport, report_path: Path) -> Path:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_markdown_report(report), encoding="utf-8")
    return report_path


def render_markdown_report(report: ValidationReport) -> str:
    counts = status_counts(report.results)
    exercised = sum(1 for result in report.results if result.normalized_status() != "skipped")
    failures = [result for result in report.results if result.normalized_status() == "failed"]
    skipped = [result for result in report.results if result.normalized_status() == "skipped"]
    warnings = [result for result in report.results if result.normalized_status() == "warning"]
    critical = [result for result in failures if is_critical_failure(result)]

    lines: list[str] = [
        "# Glass Skull UI Validation Report",
        "",
        "## Summary",
        f"- app URL: {report.app_url}",
        f"- timestamp: {report.timestamp}",
        f"- browser automation: {'available' if report.browser_available else 'unavailable'}",
        f"- automation message: {report.automation_message or '(none)'}",
        f"- load time: {report.load_time_ms:.1f} ms",
        f"- initial screenshot: {report.initial_screenshot or '(none)'}",
        f"- total controls discovered: {len(report.controls)}",
        f"- total controls exercised: {exercised}",
        f"- passed: {counts['passed']}",
        f"- failed: {counts['failed']}",
        f"- skipped: {counts['skipped']}",
        f"- warnings: {counts['warning'] + len(report.console_errors) + len(report.page_errors) + len(report.network_failures)}",
        "",
        "## Critical failures",
    ]
    lines.extend(_render_results(critical, empty="No critical failures recorded."))

    lines.extend(["", "## Failures"])
    lines.extend(_render_results(failures, empty="No failures recorded."))

    lines.extend(["", "## Skipped controls"])
    lines.extend(_render_results(skipped, include_reason=True, empty="No skipped controls recorded."))

    lines.extend(["", "## Grey-screen/stall events"])
    if report.stall_events:
        for event in report.stall_events:
            lines.extend([
                f"### {_md_bullet(event.triggering_action)}",
                f"- duration: {event.duration_s:.1f} s",
                f"- screenshot: {event.screenshot or '(none)'}",
                f"- console/network details: {_md_bullet(event.details)}",
            ])
    else:
        lines.append("No grey-screen or stall events recorded.")

    lines.extend(["", "## Browser errors"])
    if report.console_errors or report.page_errors or report.network_failures:
        for error in report.page_errors:
            lines.append(f"- page error: {_md_bullet(error)}")
        for error in report.console_errors:
            lines.append(f"- console error: {_md_bullet(error)}")
        for failure in report.network_failures:
            lines.append(f"- network failure: {_md_bullet(failure)}")
    else:
        lines.append("No browser console, page, or network failures recorded.")

    lines.extend(["", "## Control inventory"])
    if report.controls:
        grouped: dict[str, list[ControlInventoryItem]] = {}
        for control in report.controls:
            grouped.setdefault(control.section or "Unknown", []).append(control)
        for section, controls in grouped.items():
            lines.extend([
                f"### {section}",
                "| Section | Type | Label | Initial state/value | Locator |",
                "| --- | --- | --- | --- | --- |",
            ])
            lines.extend(control.to_markdown_row() for control in controls)
            lines.append("")
        if lines[-1] == "":
            lines.pop()
    else:
        lines.append("No controls were discovered.")

    lines.extend(["", "## Recommendations"])
    lines.extend(_recommendations(report, failures, skipped, warnings))
    lines.append("")
    return "\n".join(lines)


def _render_results(results: list[ActionResult], *, include_reason: bool = False, empty: str) -> list[str]:
    if not results:
        return [empty]
    lines: list[str] = []
    for result in results:
        lines.extend([
            f"### {_md_bullet(result.control)}",
            f"- section/tab: {_md_bullet(result.section)}",
            f"- action attempted: {_md_bullet(result.action)}",
            f"- expected result: {_md_bullet(result.expected_result)}",
            f"- observed result: {_md_bullet(result.observed_result)}",
        ])
        if include_reason or result.reason:
            lines.append(f"- reason: {_md_bullet(result.reason)}")
        if result.error:
            lines.append(f"- error text/console error: {_md_bullet(result.error)}")
        if result.screenshot:
            lines.append(f"- screenshot: {result.screenshot}")
        if result.duration_ms is not None:
            lines.append(f"- duration: {result.duration_ms:.1f} ms")
    return lines


def _recommendations(
    report: ValidationReport,
    failures: list[ActionResult],
    skipped: list[ActionResult],
    warnings: list[ActionResult],
) -> list[str]:
    recommendations: list[str] = []
    if not report.browser_available:
        recommendations.append("- Install or enable Playwright browser automation to exercise the live UI controls.")
    if failures:
        recommendations.append("- Review the failed controls above and reproduce them manually before applying fixes.")
    if any("destructive" in (result.reason or "") for result in skipped):
        recommendations.append("- Add a dedicated dry-run or validator fixture path for destructive save/load/clear and annotation controls.")
    if any("file upload" in (result.reason or "") for result in skipped):
        recommendations.append("- Add a small validator-owned upload fixture if file upload coverage is required.")
    if warnings or report.console_errors or report.page_errors or report.network_failures:
        recommendations.append("- Triage warnings separately from hard failures; some may reflect missing backend or map data.")
    if not recommendations:
        recommendations.append("- No fixes were applied by this validator run.")
    return recommendations


def detect_browser_automation() -> tuple[bool, str]:
    python_playwright = importlib.util.find_spec("playwright") is not None
    npx_path = shutil.which("npx")
    if python_playwright:
        detail = "Python Playwright package is available"
        if not npx_path:
            detail += "; npx is unavailable but not required for the Python runner"
        return True, detail
    pieces = ["Python Playwright package is not installed"]
    if npx_path:
        pieces.append(f"npx found at {npx_path}, but this validator requires the Python Playwright package")
    else:
        pieces.append("npx is not available")
    return False, "browser automation unavailable: " + "; ".join(pieces)


class UIValidator:
    def __init__(
        self,
        *,
        app_url: str,
        report_path: Path,
        headless: bool,
        stall_timeout: float,
        safe_mode: bool,
    ) -> None:
        self.app_url = app_url
        self.report_path = report_path
        self.headless = headless
        self.stall_timeout = stall_timeout
        self.safe_mode = safe_mode
        self.artifact_prefix = report_path.with_suffix("")
        self.controls: dict[tuple[str, str, str, str], ControlInventoryItem] = {}
        self.results: list[ActionResult] = []
        self.console_errors: list[str] = []
        self.page_errors: list[str] = []
        self.network_failures: list[str] = []
        self.stall_events: list[StallEvent] = []
        self.load_time_ms = 0.0
        self.initial_screenshot = ""
        self.browser_message = ""

    def run(self) -> ValidationReport:
        available, message = detect_browser_automation()
        self.browser_message = message
        if not available:
            self.results.append(ActionResult(
                "skipped",
                "browser automation",
                "startup",
                reason="browser automation unavailable",
                observed_result=message,
            ))
            return self._report(browser_available=False)

        try:
            from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
            from playwright.sync_api import sync_playwright
        except Exception as exc:
            self.browser_message = f"browser automation unavailable: {exc}"
            self.results.append(ActionResult(
                "skipped",
                "browser automation",
                "startup",
                reason="browser automation unavailable",
                observed_result=str(exc),
            ))
            return self._report(browser_available=False)

        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=self.headless)
                page = browser.new_page(viewport={"width": 1440, "height": 1100})
                self._attach_error_capture(page)
                try:
                    self._load_page(page, PlaywrightTimeoutError)
                    self._inventory(page)
                    self._exercise_tabs(page)
                    self._exercise_expanders(page)
                    self._inventory(page)
                    self._exercise_controls(page)
                finally:
                    browser.close()
        except Exception as exc:
            screenshot = ""
            self.results.append(ActionResult(
                "failed",
                "browser automation",
                "run validator",
                expected_result="The validator completes and writes a report.",
                observed_result="The Playwright runner raised an exception.",
                error=repr(exc),
                screenshot=screenshot,
            ))
        return self._report(browser_available=True)

    def _report(self, *, browser_available: bool) -> ValidationReport:
        return ValidationReport(
            app_url=self.app_url,
            timestamp=datetime.now().isoformat(timespec="seconds"),
            load_time_ms=self.load_time_ms,
            initial_screenshot=self.initial_screenshot,
            controls=list(self.controls.values()),
            results=self.results,
            console_errors=self.console_errors,
            page_errors=self.page_errors,
            network_failures=self.network_failures,
            stall_events=self.stall_events,
            browser_available=browser_available,
            automation_message=self.browser_message,
        )

    def _attach_error_capture(self, page: Any) -> None:
        page.on("console", lambda msg: self._capture_console(msg))
        page.on("pageerror", lambda exc: self.page_errors.append(str(exc)))
        page.on("requestfailed", lambda request: self._capture_request_failure(request))

    def _capture_console(self, msg: Any) -> None:
        if getattr(msg, "type", "") in {"error", "warning"}:
            try:
                self.console_errors.append(f"{msg.type}: {msg.text}")
            except Exception:
                self.console_errors.append(str(msg))

    def _capture_request_failure(self, request: Any) -> None:
        try:
            failure = request.failure or {}
            error_text = failure.get("errorText") if isinstance(failure, dict) else str(failure)
            self.network_failures.append(f"{request.method} {request.url}: {error_text}")
        except Exception:
            self.network_failures.append(str(request))

    def _load_page(self, page: Any, timeout_error_type: type[Exception]) -> None:
        started = time.perf_counter()
        try:
            response = page.goto(self.app_url, wait_until="domcontentloaded", timeout=20000)
            page.wait_for_timeout(1500)
            self.load_time_ms = (time.perf_counter() - started) * 1000
            status = getattr(response, "status", None)
            if status and status >= 400:
                self.results.append(ActionResult(
                    "failed",
                    "page load",
                    "open app URL",
                    expected_result="HTTP status below 400.",
                    observed_result=f"HTTP status {status}.",
                ))
            else:
                self.results.append(ActionResult(
                    "passed",
                    "page load",
                    "open app URL",
                    expected_result="Page loads.",
                    observed_result="Page loaded.",
                    duration_ms=self.load_time_ms,
                ))
            self.initial_screenshot = self._screenshot(page, "initial_load")
            self._detect_visible_streamlit_errors(page, "initial load")
        except timeout_error_type as exc:
            self.load_time_ms = (time.perf_counter() - started) * 1000
            self.results.append(ActionResult(
                "failed",
                "page load",
                "open app URL",
                expected_result="Page loads before timeout.",
                observed_result="Timed out while loading.",
                error=str(exc),
                duration_ms=self.load_time_ms,
            ))
            raise

    def _inventory(self, page: Any, section_override: str = "") -> list[ControlInventoryItem]:
        discovered = discover_visible_controls(page, section_override=section_override)
        for control in discovered:
            self.controls.setdefault(control.key(), control)
        return discovered

    def _exercise_tabs(self, page: Any) -> None:
        for control in self._inventory(page):
            if control.control_type != "tab":
                continue
            self._perform_action(page, control, "open tab", lambda locator: locator.click(timeout=4000))
            self._inventory(page, section_override=control.label)

    def _exercise_expanders(self, page: Any) -> None:
        for control in self._inventory(page):
            if control.control_type != "expander":
                continue
            self._perform_action(page, control, "open expander", lambda locator: locator.click(timeout=4000))
            self._inventory(page)

    def _exercise_controls(self, page: Any) -> None:
        attempted: set[tuple[str, str, str, str, str]] = set()
        for _pass in range(3):
            controls = self._inventory(page)
            for control in controls:
                action_key = (*control.key(), "exercise")
                if action_key in attempted:
                    continue
                attempted.add(action_key)
                self._exercise_control(page, control)
            self._inventory(page)

    def _exercise_control(self, page: Any, control: ControlInventoryItem) -> None:
        if control.disabled:
            self._skip(control, "disabled")
            return
        if control.control_type == "file_input":
            self._skip(control, "requires file upload")
            return
        if self.safe_mode and is_destructive_control(control):
            self._skip(control, "destructive")
            return
        if control.control_type in {"canvas", "map_control"}:
            self._inspect_map_control(page, control)
            return
        if control.control_type == "scroll_dot":
            self._exercise_scroll_dot(page, control)
            return
        if control.control_type == "button":
            self._exercise_button(page, control)
            return
        if control.control_type in {"checkbox", "toggle"}:
            self._exercise_toggle(page, control)
            return
        if control.control_type in {"radio", "segmented_option"}:
            self._exercise_radio(page, control)
            return
        if control.control_type == "selectbox":
            self._exercise_selectbox(page, control)
            return
        if control.control_type == "slider":
            self._exercise_slider(page, control)
            return
        if control.control_type == "text_input":
            self._exercise_text(page, control, multiline=False)
            return
        if control.control_type == "text_area":
            self._exercise_text(page, control, multiline=True)
            return
        if control.control_type == "tab":
            self._perform_action(page, control, "open tab", lambda locator: locator.click(timeout=4000))
            return
        if control.control_type == "expander":
            self._perform_action(page, control, "toggle expander", lambda locator: locator.click(timeout=4000))
            return
        self._skip(control, "unavailable")

    def _exercise_button(self, page: Any, control: ControlInventoryItem) -> None:
        label = control.label.lower()
        if "send" in label:
            self._prepare_single_prompt(page)
        elif label.startswith("run ") and "prompt" in label:
            self._prepare_batch_prompt(page)
        action = "click button"
        expected = "Button click does not crash the app and shows a response, visible error, or state change."
        self._perform_action(page, control, action, lambda locator: locator.click(timeout=5000), expected=expected)

    def _exercise_toggle(self, page: Any, control: ControlInventoryItem) -> None:
        def action(locator: Any) -> None:
            locator.click(timeout=4000)
            page.wait_for_timeout(250)
            locator.click(timeout=4000)

        self._perform_action(page, control, "toggle on/off", action)

    def _exercise_radio(self, page: Any, control: ControlInventoryItem) -> None:
        self._perform_action(page, control, "select radio/segmented option", lambda locator: locator.click(timeout=4000))

    def _exercise_selectbox(self, page: Any, control: ControlInventoryItem) -> None:
        def action(locator: Any) -> None:
            option_labels = selectbox_options(page, locator)
            if not option_labels:
                raise RuntimeError("No visible selectbox options found.")
            for option in sampled_options(option_labels):
                locator.click(timeout=4000)
                page.get_by_role("option", name=option).click(timeout=4000)
                page.wait_for_timeout(250)

        self._perform_action(page, control, "select available options", action)

    def _exercise_slider(self, page: Any, control: ControlInventoryItem) -> None:
        def action(locator: Any) -> None:
            locator.focus(timeout=4000)
            for key in ("Home", "End", "ArrowLeft", "ArrowRight"):
                locator.press(key, timeout=2000)
                page.wait_for_timeout(150)

        self._perform_action(page, control, "move min/mid/max", action)

    def _exercise_text(self, page: Any, control: ControlInventoryItem, *, multiline: bool) -> None:
        original = control.initial_value
        value = VALIDATOR_BATCH if multiline and "prompt" in control.label.lower() else VALIDATOR_TEXT

        def action(locator: Any) -> None:
            locator.fill(value, timeout=4000)
            page.wait_for_timeout(250)
            locator.fill(original, timeout=4000)

        self._perform_action(page, control, "fill and restore text", action)

    def _exercise_scroll_dot(self, page: Any, control: ControlInventoryItem) -> None:
        def action(locator: Any) -> None:
            target = locator.get_attribute("data-scroll-target", timeout=2000) or ""
            locator.click(timeout=4000)
            page.wait_for_timeout(700)
            if target:
                near_top = page.evaluate(
                    """targetId => {
                        const el = document.getElementById(targetId);
                        if (!el) return false;
                        const rect = el.getBoundingClientRect();
                        return rect.top >= -20 && rect.top <= 220;
                    }""",
                    target,
                )
                if not near_top:
                    raise RuntimeError(f"Scroll target {target} was not near the top after click.")

        self._perform_action(page, control, "click scroll dot", action, expected="Target section scrolls near the top.")

    def _inspect_map_control(self, page: Any, control: ControlInventoryItem) -> None:
        visible = locator_count(page, control.locator) > 0
        status = "passed" if visible else "warning"
        observed = "Map/canvas control is visible." if visible else "Map/canvas control is unavailable."
        reason = "" if visible else "requires map data"
        self.results.append(ActionResult(
            status,
            control.label or control.control_type,
            "inspect map/canvas control",
            section=control.section,
            expected_result="Map/canvas control can be inspected without requiring map data.",
            observed_result=observed,
            reason=reason,
        ))

    def _perform_action(
        self,
        page: Any,
        control: ControlInventoryItem,
        action_name: str,
        action: Any,
        *,
        expected: str = "Action changes state or returns with no app crash.",
    ) -> None:
        label = control.label or control.control_type
        started = time.perf_counter()
        screenshot = ""
        try:
            locator = page.locator(control.locator).first
            if callable(locator):
                locator = page.locator(control.locator).first()
            if locator.count() == 0:
                raise RuntimeError("Control locator is no longer available.")
            action(locator)
            stall = self._wait_after_action(page, f"{label}: {action_name}")
            errors = visible_streamlit_errors(page)
            elapsed = (time.perf_counter() - started) * 1000
            if stall:
                screenshot = stall.screenshot
                self.results.append(ActionResult(
                    "failed",
                    label,
                    action_name,
                    section=control.section,
                    expected_result=expected,
                    observed_result="Loading overlay or spinner remained past the stall threshold.",
                    screenshot=screenshot,
                    duration_ms=elapsed,
                ))
            elif errors:
                screenshot = self._screenshot(page, f"error_{slugify(label)}")
                self.results.append(ActionResult(
                    "failed",
                    label,
                    action_name,
                    section=control.section,
                    expected_result=expected,
                    observed_result="Visible Streamlit error appeared.",
                    error=" | ".join(errors[:5]),
                    screenshot=screenshot,
                    duration_ms=elapsed,
                ))
            else:
                self.results.append(ActionResult(
                    "passed",
                    label,
                    action_name,
                    section=control.section,
                    expected_result=expected,
                    observed_result="No visible crash or stall detected.",
                    duration_ms=elapsed,
                ))
        except Exception as exc:
            screenshot = self._screenshot(page, f"failure_{slugify(label)}")
            self.results.append(ActionResult(
                "failed",
                label,
                action_name,
                section=control.section,
                expected_result=expected,
                observed_result="Action raised an automation or UI error.",
                error=str(exc),
                screenshot=screenshot,
                duration_ms=(time.perf_counter() - started) * 1000,
            ))

    def _skip(self, control: ControlInventoryItem, reason: str) -> None:
        self.results.append(ActionResult(
            "skipped",
            control.label or control.control_type,
            "exercise control",
            section=control.section,
            expected_result="Control is exercised only when safe and available.",
            observed_result=f"Skipped: {reason}.",
            reason=reason,
        ))

    def _wait_after_action(self, page: Any, action_label: str) -> StallEvent | None:
        page.wait_for_timeout(350)
        started = time.perf_counter()
        while loading_overlay_visible(page):
            if time.perf_counter() - started > self.stall_timeout:
                screenshot = self._screenshot(page, f"stall_{slugify(action_label)}")
                details = "; ".join((self.console_errors + self.network_failures)[-5:])
                event = StallEvent(
                    triggering_action=action_label,
                    duration_s=time.perf_counter() - started,
                    screenshot=screenshot,
                    details=details,
                )
                self.stall_events.append(event)
                return event
            page.wait_for_timeout(250)
        page.wait_for_timeout(150)
        return None

    def _detect_visible_streamlit_errors(self, page: Any, action_label: str) -> None:
        errors = visible_streamlit_errors(page)
        if errors:
            self.results.append(ActionResult(
                "failed",
                action_label,
                "scan for visible Streamlit errors",
                expected_result="No visible exception blocks.",
                observed_result="Visible Streamlit error appeared.",
                error=" | ".join(errors[:5]),
                screenshot=self._screenshot(page, f"streamlit_error_{slugify(action_label)}"),
            ))

    def _prepare_single_prompt(self, page: Any) -> None:
        self._try_fill_by_label(page, "Target Node IDs", "L0-N0")
        self._try_fill_by_label(page, "Send a local prompt", VALIDATOR_PROMPT)

    def _prepare_batch_prompt(self, page: Any) -> None:
        self._click_text(page, "Batch run")
        page.wait_for_timeout(300)
        self._try_fill_by_label(page, "Target Node IDs", "L0-N0")
        self._try_fill_by_label(page, "Prompts, one per line", VALIDATOR_BATCH)

    def _try_fill_by_label(self, page: Any, label: str, value: str) -> bool:
        try:
            page.get_by_label(label).fill(value, timeout=2500)
            return True
        except Exception:
            pass
        try:
            page.get_by_placeholder(label).fill(value, timeout=2500)
            return True
        except Exception:
            return False

    def _click_text(self, page: Any, text: str) -> bool:
        for getter in (
            lambda: page.get_by_role("button", name=text),
            lambda: page.get_by_role("radio", name=text),
            lambda: page.get_by_text(text, exact=True),
        ):
            try:
                getter().click(timeout=2000)
                return True
            except Exception:
                continue
        return False

    def _screenshot(self, page: Any, name: str) -> str:
        try:
            path = self.artifact_prefix.parent / f"{self.artifact_prefix.name}_{slugify(name)}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(path), full_page=True, timeout=5000)
            return str(path)
        except Exception:
            return ""


def discover_visible_controls(page: Any, *, section_override: str = "") -> list[ControlInventoryItem]:
    rows = page.evaluate(
        """sectionOverride => {
          const visible = (el) => {
            if (!el || el.nodeType !== Node.ELEMENT_NODE) return false;
            const style = window.getComputedStyle(el);
            if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') return false;
            const rect = el.getBoundingClientRect();
            return rect.width > 0 && rect.height > 0;
          };
          const clean = (value) => String(value || '').replace(/\\s+/g, ' ').trim();
          const cssEscape = (value) => {
            if (window.CSS && window.CSS.escape) return window.CSS.escape(value);
            return String(value).replace(/[^a-zA-Z0-9_-]/g, '\\\\$&');
          };
          const cssPath = (el) => {
            if (el.id) return `#${cssEscape(el.id)}`;
            const parts = [];
            let cur = el;
            while (cur && cur.nodeType === Node.ELEMENT_NODE && cur !== document.body) {
              let part = cur.localName.toLowerCase();
              const testId = cur.getAttribute('data-testid');
              if (testId) part += `[data-testid="${testId}"]`;
              const parent = cur.parentElement;
              if (parent) {
                const same = Array.from(parent.children).filter((child) => child.localName === cur.localName);
                if (same.length > 1) part += `:nth-of-type(${same.indexOf(cur) + 1})`;
              }
              parts.unshift(part);
              cur = parent;
            }
            return parts.join(' > ');
          };
          const previousSection = (el) => {
            if (sectionOverride) return sectionOverride;
            const candidates = Array.from(document.querySelectorAll(
              'h1,h2,h3,[class*="gs-section-title"],summary,[role="tab"][aria-selected="true"]'
            )).filter(visible);
            let best = '';
            for (const candidate of candidates) {
              const position = candidate.compareDocumentPosition(el);
              if (position & Node.DOCUMENT_POSITION_FOLLOWING) {
                best = clean(candidate.innerText || candidate.textContent || candidate.getAttribute('aria-label'));
              }
            }
            return best || 'Unknown';
          };
          const labelFor = (el) => {
            const direct = clean(
              el.getAttribute('aria-label') ||
              el.getAttribute('title') ||
              el.getAttribute('placeholder') ||
              el.getAttribute('value')
            );
            if (direct) return direct;
            if (el.id) {
              const explicit = document.querySelector(`label[for="${cssEscape(el.id)}"]`);
              if (explicit) {
                const explicitText = clean(explicit.innerText || explicit.textContent);
                if (explicitText) return explicitText;
              }
            }
            const label = el.closest('label');
            if (label) {
              const labelText = clean(label.innerText || label.textContent);
              if (labelText) return labelText;
            }
            const text = clean(el.innerText || el.textContent);
            if (text) return text.slice(0, 140);
            const container = el.closest('[data-testid], div');
            const containerText = clean(container && (container.innerText || container.textContent));
            return containerText.slice(0, 140);
          };
          const initialValue = (el, type) => {
            if (el.disabled || el.getAttribute('aria-disabled') === 'true') return 'disabled';
            if (type === 'checkbox' || type === 'toggle' || type === 'radio' || type === 'segmented_option') {
              return clean(el.getAttribute('aria-checked') || el.checked || el.getAttribute('aria-selected'));
            }
            if (type === 'slider') return clean(el.getAttribute('aria-valuenow') || el.value);
            if (type === 'text_input' || type === 'text_area') return clean(el.value);
            if (type === 'tab') return clean(el.getAttribute('aria-selected'));
            return clean(el.getAttribute('aria-expanded') || el.innerText || el.textContent).slice(0, 140);
          };
          const disabled = (el) => Boolean(el.disabled || el.getAttribute('aria-disabled') === 'true');
          const specs = [
            ['button', 'button:not([role="tab"])'],
            ['button', '[role="button"]:not(button):not([role="tab"])'],
            ['checkbox', 'input[type="checkbox"], [role="checkbox"]'],
            ['toggle', '[role="switch"]'],
            ['radio', 'input[type="radio"], [role="radio"]'],
            ['segmented_option', '[data-baseweb="button-group"] button'],
            ['selectbox', '[role="combobox"], [data-baseweb="select"]'],
            ['slider', '[role="slider"], input[type="range"]'],
            ['text_input', 'input:not([type]), input[type="text"], input[type="search"], input[type="url"], input[type="number"]'],
            ['text_area', 'textarea'],
            ['tab', '[role="tab"]'],
            ['expander', '[data-testid="stExpander"] summary, details summary'],
            ['file_input', 'input[type="file"]'],
            ['scroll_dot', '.gs-scroll-dot'],
            ['map_control', 'canvas, iframe[title*="component" i]'],
          ];
          const rows = [];
          const seen = new Set();
          for (const [type, selector] of specs) {
            for (const el of Array.from(document.querySelectorAll(selector))) {
              if (!visible(el) || seen.has(el)) continue;
              seen.add(el);
              rows.push({
                control_type: type,
                label: labelFor(el),
                locator: cssPath(el),
                section: previousSection(el),
                initial_value: initialValue(el, type),
                disabled: disabled(el),
              });
            }
          }
          return rows;
        }""",
        section_override,
    )
    return [
        ControlInventoryItem(
            control_type=str(row.get("control_type") or ""),
            label=str(row.get("label") or ""),
            locator=str(row.get("locator") or ""),
            section=str(row.get("section") or ""),
            initial_value=str(row.get("initial_value") or ""),
            disabled=bool(row.get("disabled")),
        )
        for row in rows
    ]


def locator_count(page: Any, selector: str) -> int:
    try:
        return page.locator(selector).count()
    except Exception:
        return 0


def selectbox_options(page: Any, locator: Any) -> list[str]:
    locator.click(timeout=4000)
    page.wait_for_timeout(250)
    labels = page.evaluate(
        """() => Array.from(document.querySelectorAll('[role="option"]'))
          .filter((el) => {
            const rect = el.getBoundingClientRect();
            const style = window.getComputedStyle(el);
            return rect.width > 0 && rect.height > 0 && style.visibility !== 'hidden';
          })
          .map((el) => String(el.innerText || el.textContent || '').replace(/\\s+/g, ' ').trim())
          .filter(Boolean)
        """
    )
    return [str(label) for label in labels]


def sampled_options(options: list[str]) -> list[str]:
    if len(options) <= 3:
        return options
    middle = len(options) // 2
    selected = [options[0], options[middle], options[-1]]
    deduped: list[str] = []
    for option in selected:
        if option not in deduped:
            deduped.append(option)
    return deduped


def visible_streamlit_errors(page: Any) -> list[str]:
    try:
        rows = page.evaluate(
            """() => {
              const selectors = [
                '[data-testid="stException"]',
                '.stException',
                '[data-testid="stAlert"]',
                '[role="alert"]'
              ];
              const texts = [];
              for (const selector of selectors) {
                for (const el of Array.from(document.querySelectorAll(selector))) {
                  const rect = el.getBoundingClientRect();
                  if (rect.width <= 0 || rect.height <= 0) continue;
                  const text = String(el.innerText || el.textContent || '').replace(/\\s+/g, ' ').trim();
                  if (/exception|traceback|error|failed|could not/i.test(text)) texts.push(text.slice(0, 500));
                }
              }
              return Array.from(new Set(texts));
            }"""
        )
        return [str(row) for row in rows]
    except Exception:
        return []


def loading_overlay_visible(page: Any) -> bool:
    try:
        return bool(page.evaluate(
            """() => {
              const selectors = [
                '[data-testid="stStatusWidget"]',
                '[data-testid="stSpinner"]',
                '.stSpinner',
                '[class*="stSpinner"]',
                '[aria-label*="running" i]',
                '[aria-label*="loading" i]'
              ];
              return selectors.some((selector) => Array.from(document.querySelectorAll(selector)).some((el) => {
                const rect = el.getBoundingClientRect();
                const style = window.getComputedStyle(el);
                return rect.width > 0 && rect.height > 0 && style.visibility !== 'hidden';
              }));
            }"""
        ))
    except Exception:
        return False


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate the visible Glass Skull Streamlit UI and write a markdown report.")
    parser.add_argument("--url", default=DEFAULT_APP_URL, help=f"Streamlit app URL. Default: {DEFAULT_APP_URL}")
    parser.add_argument("--report-path", type=Path, default=None, help="Markdown report path.")
    parser.add_argument("--stall-timeout", type=float, default=10.0, help="Seconds before spinner/overlay is reported as a stall.")
    parser.add_argument("--safe-mode", dest="safe_mode", action="store_true", default=True, help="Skip destructive controls. Default.")
    parser.add_argument("--no-safe-mode", dest="safe_mode", action="store_false", help="Allow destructive controls. Not recommended.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--headless", dest="headless", action="store_true", default=True, help="Run browser headless. Default.")
    mode.add_argument("--headed", dest="headless", action="store_false", help="Run browser with a visible window.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]
    report_path = args.report_path or default_report_path(repo_root)
    validator = UIValidator(
        app_url=args.url,
        report_path=report_path,
        headless=bool(args.headless),
        stall_timeout=float(args.stall_timeout),
        safe_mode=bool(args.safe_mode),
    )
    report = validator.run()
    write_markdown_report(report, report_path)
    if not report.browser_available:
        print("browser automation unavailable")
    print(f"UI validation report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
