from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import ui_validator


def test_control_inventory_model_round_trips_visible_control_details() -> None:
    control = ui_validator.ControlInventoryItem(
        control_type="button",
        label="Send",
        locator="role=button[name='Send']",
        section="Run",
        initial_value="enabled",
    )

    assert control.to_markdown_row() == "| Run | button | Send | enabled | role=button[name='Send'] |"


def test_destructive_control_classification_skips_clear_delete_and_overwrite_actions() -> None:
    assert ui_validator.is_destructive_control(ui_validator.ControlInventoryItem("button", "Delete tag"))
    assert ui_validator.is_destructive_control(ui_validator.ControlInventoryItem("button", "Clear workspace"))
    assert ui_validator.is_destructive_control(ui_validator.ControlInventoryItem("button", "Overwrite saved workspace"))
    assert not ui_validator.is_destructive_control(ui_validator.ControlInventoryItem("button", "Load latest chat"))
    assert not ui_validator.is_destructive_control(ui_validator.ControlInventoryItem("button", "Check server"))


def test_status_counts_group_pass_fail_skip_warning() -> None:
    results = [
        ui_validator.ActionResult("passed", "Send", "clicked"),
        ui_validator.ActionResult("failed", "Map mode", "select option"),
        ui_validator.ActionResult("skipped", "Delete tag", "skip", reason="destructive"),
        ui_validator.ActionResult("warning", "Batch prompt file", "inspect", reason="requires file upload"),
    ]

    assert ui_validator.status_counts(results) == {
        "passed": 1,
        "failed": 1,
        "skipped": 1,
        "warning": 1,
    }


def test_default_report_path_uses_reports_directory_and_timestamp() -> None:
    path = ui_validator.default_report_path(Path("/repo"), "20260629_141500")

    assert path == Path("/repo/data/reports/ui_validation_20260629_141500.md")


def test_report_generation_includes_browser_unavailable_skip_and_inventory(tmp_path: Path) -> None:
    report_path = tmp_path / "ui_validation.md"
    report = ui_validator.ValidationReport(
        app_url="http://127.0.0.1:8501",
        timestamp="2026-06-29T14:15:00",
        load_time_ms=125.5,
        initial_screenshot="data/reports/ui_validation_20260629_141500_initial.png",
        controls=[
            ui_validator.ControlInventoryItem("button", "Send", "role=button[name='Send']", "Run", "enabled"),
            ui_validator.ControlInventoryItem("slider", "Temperature", "label=Temperature", "Run", "0.8"),
        ],
        results=[
            ui_validator.ActionResult("skipped", "browser automation", "startup", reason="browser automation unavailable"),
            ui_validator.ActionResult("passed", "Temperature", "move slider"),
        ],
        console_errors=["console boom"],
        network_failures=["GET /missing 404"],
    )

    output = ui_validator.write_markdown_report(report, report_path)

    assert output == report_path
    text = report_path.read_text(encoding="utf-8")
    assert "# Glass Skull UI Validation Report" in text
    assert "- app URL: http://127.0.0.1:8501" in text
    assert "- total controls discovered: 2" in text
    assert "- skipped: 1" in text
    assert "browser automation unavailable" in text
    assert "| Run | button | Send | enabled | role=button[name='Send'] |" in text
    assert re.search(r"## Skipped controls\s+.*browser automation", text, flags=re.S)
