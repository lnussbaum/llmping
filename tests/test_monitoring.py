"""Monitoring wrapper report tests (scripts/llmping-run.py)."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).parent.parent / "scripts" / "llmping-run.py"


def _write_report(tmp_path: Path, rows: list[dict]) -> str:
    history = tmp_path / "history"
    history.mkdir()
    (history / "2026-01-01.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    site = tmp_path / "site"
    spec = importlib.util.spec_from_file_location("llmping_run", SCRIPT)
    assert spec is not None and spec.loader is not None
    wrapper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wrapper)
    code = wrapper.cmd_report(
        argparse.Namespace(
            history=str(history),
            site=str(site),
            days=None,
            probes=str(tmp_path / "missing-probes.yaml"),
        )
    )
    assert code == 0
    return (site / "index.html").read_text(encoding="utf-8")


def test_report_survives_a_target_with_only_no_report_runs(tmp_path: Path) -> None:
    html = _write_report(
        tmp_path,
        [{"ts": "2026-01-01T00:00:00+00:00", "target": "t", "exit": 124, "report": None}],
    )
    assert 'class="dot down"' in html
    assert "loss last</span>?" in html


def test_report_card_uses_the_newest_run_not_an_older_success(tmp_path: Path) -> None:
    ok = {
        "ts": "2026-01-01T00:00:00+00:00",
        "target": "t",
        "exit": 0,
        "report": {"stats": {"loss_pct": 0.0, "e2e": {"avg": 10.0}, "ttft": {"avg": 5.0}}},
    }
    down = {"ts": "2026-01-02T00:00:00+00:00", "target": "t", "exit": 124, "report": None}
    html = _write_report(tmp_path, [ok, down])
    assert 'class="dot down"' in html
    assert "loss last</span>?" in html
    assert "loss last</span>0%" not in html
