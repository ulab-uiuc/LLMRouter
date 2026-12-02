"""Tests for the generic Hermes handoff check (dry-run + live fallback loop)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))

import hermes_handoff_check as hhc  # noqa: E402


def _decision(slug: str = "openai-gpt-6-luna") -> dict:
    return {"model_slug": slug, "fallback_used": False}


def test_dry_run_builds_command_from_decision(tmp_path, capsys):
    d = tmp_path / "decision.json"
    d.write_text(json.dumps(_decision()), encoding="utf-8")
    rc = hhc.main(["--decision", str(d), "--task", "hello world"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert out["dry_run"] is True
    assert out["command"][:3] == ["hermes", "-z", "hello world"]
    assert "-m" in out["command"]


def test_model_map_is_applied(tmp_path, capsys):
    d = tmp_path / "decision.json"
    m = tmp_path / "model_map.json"
    d.write_text(json.dumps(_decision("research")), encoding="utf-8")
    m.write_text(json.dumps({"research": "upstage/solar-mini4:free"}), encoding="utf-8")
    rc = hhc.main(["--decision", str(d), "--model-map", str(m), "--task", "t"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert out["command"][out["command"].index("-m") + 1] == "upstage/solar-mini4:free"


def test_yolo_is_explicit(tmp_path, capsys):
    d = tmp_path / "decision.json"
    d.write_text(json.dumps(_decision()), encoding="utf-8")
    rc = hhc.main(["--decision", str(d), "--task", "t", "--yolo"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert "--yolo" in out["command"]


def test_invalid_inputs_fail_closed(tmp_path, capsys):
    d = tmp_path / "decision.json"
    d.write_text(json.dumps(_decision()), encoding="utf-8")
    # no task and no task-file
    assert hhc.main(["--decision", str(d)]) == 2
    # both task and task-file
    f = tmp_path / "task.txt"
    f.write_text("hi", encoding="utf-8")
    assert hhc.main(["--decision", str(d), "--task", "t", "--task-file", str(f)]) == 2
    # malformed model map
    bad = tmp_path / "bad.json"
    bad.write_text('{"a": 1}', encoding="utf-8")
    assert hhc.main(["--decision", str(d), "--model-map", str(bad), "--task", "t"]) == 2


def test_candidate_models_from_list():
    model_map = {"s": ["primary/m", "fallback/a", "fallback/b"]}
    assert hhc.candidate_models(_decision("s"), model_map) == [
        "primary/m", "fallback/a", "fallback/b",
    ]
    assert hhc.resolve_model(_decision("s"), model_map) == "primary/m"


def test_candidate_models_missing_key_falls_back_to_slug():
    assert hhc.candidate_models(_decision("nope"), {}) == ["nope"]


def test_run_handoff_uses_fallback_when_primary_fails(monkeypatch):
    def fake_run(cmd, capture_output, text, timeout, check):
        model = cmd[cmd.index("-m") + 1]
        rc = 0 if model == "fallback/a" else 1
        return type("R", (), {"returncode": rc, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = hhc.run_handoff("task", ["primary/x", "fallback/a"], ".", 30, False)
    assert result["guard_ok"] is True
    assert result["model"] == "fallback/a"


def test_run_handoff_stops_after_first_success(monkeypatch):
    calls: list[str] = []

    def fake_run(cmd, capture_output, text, timeout, check):
        model = cmd[cmd.index("-m") + 1]
        calls.append(model)
        return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = hhc.run_handoff("task", ["primary/x", "fallback/a"], ".", 30, False)
    assert result["guard_ok"] is True
    assert calls == ["primary/x"]


def test_run_handoff_all_fail_returns_last_failure(monkeypatch):
    def fake_run(cmd, capture_output, text, timeout, check):
        return type("R", (), {"returncode": 1, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = hhc.run_handoff("task", ["a", "b", "c"], ".", 30, False)
    assert result["guard_ok"] is False
    assert result["model"] == "c"
    assert result["exit_code"] == 1


def test_run_handoff_respects_max_fallback(monkeypatch):
    calls: list[str] = []

    def fake_run(cmd, capture_output, text, timeout, check):
        model = cmd[cmd.index("-m") + 1]
        calls.append(model)
        return type("R", (), {"returncode": 1, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = hhc.run_handoff("task", ["p", "f1", "f2", "f3"], ".", 30, False, max_fallback=2)
    assert calls == ["p", "f1", "f2"]
    assert result["model"] == "f2"
    assert result["guard_ok"] is False


def test_run_handoff_timeout_counts_as_failure(monkeypatch):
    def boom(cmd, capture_output, text, timeout, check):
        raise subprocess.TimeoutExpired(cmd, timeout)

    monkeypatch.setattr(subprocess, "run", boom)
    result = hhc.run_handoff("task", ["a"], ".", 1, False)
    assert result["guard_ok"] is False
    assert result["exit_code"] == 124
