"""Monitoring wrapper report tests (scripts/llmping-run.py)."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

SCRIPT = Path(__file__).parent.parent / "scripts" / "llmping-run.py"


def _wrapper():
    spec = importlib.util.spec_from_file_location("llmping_run", SCRIPT)
    assert spec is not None and spec.loader is not None
    wrapper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wrapper)
    return wrapper


def _write_report(tmp_path: Path, rows: list[dict]) -> str:
    history = tmp_path / "history"
    history.mkdir()
    (history / "2026-01-01.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    site = tmp_path / "site"
    wrapper = _wrapper()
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


def test_llmping_argv_forwards_current_run_options(monkeypatch):
    wrapper = _wrapper()
    monkeypatch.setattr(wrapper, "_llmping_bin", lambda: "llmping")
    argv = wrapper._llmping_argv(
        {
            "provider": "p",
            "model": "m",
            "scenario": "agentic",
            "count": 2,
            "interval": 0.5,
            "timeout": 30,
            "extra_body": {"temperature": 0},
            "api": "anthropic",
            "reasoning_effort": "high",
            "pad": 100,
            "nonce": True,
        },
        "/tmp/providers.yaml",
    )
    assert argv == [
        "llmping",
        "--format",
        "json",
        "--provider",
        "p",
        "--model",
        "m",
        "--providers",
        "/tmp/providers.yaml",
        "--scenario",
        "agentic",
        "--count",
        "2",
        "--interval",
        "0.5",
        "--timeout",
        "30",
        "--extra-body",
        '{"temperature": 0}',
        "--api",
        "anthropic",
        "--reasoning-effort",
        "high",
        "--pad",
        "100",
        "--nonce",
    ]


def test_llmping_argv_normalizes_integral_floats_for_core_parser(tmp_path, monkeypatch):
    wrapper = _wrapper()
    monkeypatch.setattr(wrapper, "_llmping_bin", lambda: "llmping")
    path = tmp_path / "probes.yaml"
    path.write_text(
        yaml.safe_dump(
            {"targets": [{"name": "t", "provider": "p", "model": "m", "count": 1.0, "pad": 2.0}]}
        )
    )
    target = wrapper._load_targets(path, None)[0]
    argv = wrapper._llmping_argv(target, None)
    count = argv[argv.index("--count") + 1]
    pad = argv[argv.index("--pad") + 1]
    assert count == "1"
    assert pad == "2"

    from llmping.cli import _resolve_count
    from llmping.config import Target

    assert _resolve_count(count) == 1
    assert Target(model="m", padding=int(pad)).padding == 2


def test_probe_timeout_is_turn_aware_and_honors_overrides():
    wrapper = _wrapper()
    assert wrapper._probe_timeout({}) == 181.0
    assert wrapper._probe_timeout({"scenario": "agentic-basic"}) == 481.0
    assert wrapper._probe_timeout({"scenario": "agentic"}) == 601.0
    custom = {"scenario": "agentic", "count": 2, "interval": 1, "timeout": 10, "max_turns": 3}
    assert wrapper._probe_timeout(custom) == 182.0
    assert wrapper._probe_timeout({"overall_timeout": 12.5}) == 12.5


def test_target_validation_rejects_unknown_keys(tmp_path):
    wrapper = _wrapper()
    path = tmp_path / "probes.yaml"
    path.write_text(
        yaml.safe_dump({"targets": [{"name": "t", "provider": "p", "model": "m", "typo": 1}]})
    )
    with pytest.raises(SystemExit, match="unknown key"):
        wrapper._load_targets(path, None)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"count": "inf"}, "count.*finite integer"),
        ({"count": float("inf")}, "count.*finite integer"),
        ({"pad": float("inf")}, "pad.*finite integer"),
        ({"max_turns": float("inf")}, "max_turns.*finite integer"),
        ({"count": 0}, "count"),
        ({"interval": 0}, "interval"),
        ({"timeout": float("nan")}, "timeout"),
        ({"pad": -1}, "pad"),
        ({"max_turns": 0}, "max_turns"),
        ({"nonce": "yes"}, "nonce"),
        ({"api": ""}, "api"),
        ({"reasoning_effort": " "}, "reasoning_effort"),
        ({"extra_body": []}, "extra_body"),
    ],
)
def test_target_validation_rejects_invalid_options(tmp_path, overrides, match):
    wrapper = _wrapper()
    target = {"name": "t", "provider": "p", "model": "m", **overrides}
    path = tmp_path / "probes.yaml"
    path.write_text(yaml.safe_dump({"targets": [target]}))
    with pytest.raises(SystemExit, match=match):
        wrapper._load_targets(path, None)
