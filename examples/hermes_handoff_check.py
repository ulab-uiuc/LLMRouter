#!/usr/bin/env python3
"""Check a bridge decision against a Hermes one-shot handoff.

General (harness-agnostic) tool: given a route decision JSON and an optional
model map, build the Hermes command and either print it (dry-run, default) or
execute it (``--live``).

Model map support
-----------------
The map maps each model slug to either a single Hermes model ID (legacy) or a
list of model IDs ``[primary, fallback1, ...]``.  In live mode the primary
candidate is tried first; if it exits non-zero the next fallback is tried, up
to ``--max-fallback`` candidates (``-1`` = unlimited).  This mirrors what a
native per-turn model-selection hook would do, so any harness can use it
without waiting for such a hook.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


def load_decision(path: str) -> dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read decision JSON: {path}") from exc
    if not isinstance(data, dict):
        raise ValueError("decision must be a JSON object")
    return data


def load_model_map(path: str | None) -> dict[str, str | list[str]]:
    """Load a JSON mapping from model slug to a model ID or a list of model IDs.

    The mapping may contain a single model ID (the legacy format) or a list
    of model IDs.  When a list is provided the first element is treated as the
    primary model and the remaining elements are fallback candidates.
    """
    if not path:
        return {}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read model map: {path}") from exc
    if not isinstance(data, dict):
        raise ValueError("model map must be a JSON object")
    for key, value in data.items():
        if not isinstance(key, str):
            raise ValueError(f"model map key must be a string, got {type(key).__name__}")
        if isinstance(value, str):
            continue
        if isinstance(value, list):
            if not all(isinstance(item, str) for item in value):
                raise ValueError("model map values that are lists must contain only strings")
            continue
        raise ValueError(
            f"model map value for key '{key}' must be a string or a list of strings, got {type(value).__name__}"
        )
    return data


def candidate_models(decision: dict[str, Any], model_map: dict[str, str | list[str]]) -> list[str]:
    """Return the ordered list of model IDs to try for a decision's model_slug.

    A missing map entry falls back to the slug itself so the tool always has
    at least one candidate.
    """
    slug = decision.get("model_slug")
    if not isinstance(slug, str) or not slug.strip():
        raise ValueError("decision has no model_slug")
    mapping = model_map.get(slug, slug)
    if isinstance(mapping, list):
        return [m for m in mapping if isinstance(m, str)] or [slug]
    return [mapping]


def resolve_model(decision: dict[str, Any], model_map: dict[str, str | list[str]]) -> str:
    """Return the primary model ID for a decision (first candidate)."""
    return candidate_models(decision, model_map)[0]


def build_command(task: str, model: str, workdir: str, yolo: bool = False) -> list[str]:
    command = [
        "hermes",
        "-z",
        task,
        "-m",
        model,
        "--in",
        workdir,
    ]
    if yolo:
        command.insert(1, "--yolo")
    return command


def run_handoff(
    task: str,
    models: list[str],
    workdir: str,
    timeout: int,
    yolo: bool,
    max_fallback: int | None = None,
) -> dict[str, Any]:
    """Run the harness across candidate models, returning the first success.

    Candidate models are tried in order; the first exit code 0 wins.  When all
    candidates fail, the last attempt is returned with ``guard_ok: False``.
    """
    if max_fallback is not None and max_fallback >= 0 and len(models) > 1:
        models = models[: 1 + max_fallback]

    last: dict[str, Any] = {
        "model": models[-1] if models else "",
        "exit_code": 1,
        "guard_ok": False,
        "stdout": "",
        "stderr": "",
    }
    for model in models:
        command = build_command(task, model, workdir, yolo)
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            last = {
                "model": model,
                "exit_code": result.returncode,
                "guard_ok": result.returncode == 0,
                "stdout": result.stdout,
                "stderr": result.stderr,
            }
        except (OSError, subprocess.TimeoutExpired) as exc:
            last = {
                "model": model,
                "exit_code": 124 if isinstance(exc, subprocess.TimeoutExpired) else 2,
                "guard_ok": False,
                "stdout": "",
                "stderr": str(exc),
            }
        if last["guard_ok"]:
            return last
    return last


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decision", required=True, help="Route decision JSON")
    parser.add_argument("--task", help="Task text for Hermes")
    parser.add_argument("--task-file", help="Read task text from a file")
    parser.add_argument("--model-map", help="Optional JSON map from slug to Hermes model ID(s)")
    parser.add_argument("--workdir", default=".", help="Workspace for Hermes")
    parser.add_argument("--timeout", type=int, default=120, help="Live-call timeout in seconds")
    parser.add_argument(
        "--max-fallback",
        type=int,
        default=10,
        help="Max fallback models tried after the primary (0 = primary only, -1 = unlimited)",
    )
    parser.add_argument("--live", action="store_true", help="Actually run Hermes")
    parser.add_argument(
        "--yolo",
        action="store_true",
        help="Pass --yolo to Hermes; required for unattended live runs",
    )
    args = parser.parse_args(argv)

    try:
        decision = load_decision(args.decision)
        model_map = load_model_map(args.model_map)
        models = candidate_models(decision, model_map)

        if bool(args.task) == bool(args.task_file):
            raise ValueError("provide exactly one of --task or --task-file")
        if args.task_file:
            task = Path(args.task_file).read_text(encoding="utf-8").strip()
        else:
            task = (args.task or "").strip()
        if not task:
            raise ValueError("task must not be empty")
    except ValueError as exc:
        print(f"hermes-handoff: {exc}", file=sys.stderr)
        return 2

    if not args.live:
        primary = models[0]
        command = build_command(task, primary, args.workdir, args.yolo)
        print(
            json.dumps(
                {"dry_run": True, "command": command, "candidates": models},
                indent=2,
            )
        )
        return 0

    result = run_handoff(task, models, args.workdir, args.timeout, args.yolo, args.max_fallback)
    print(
        json.dumps(
            {
                "dry_run": False,
                "model": result["model"],
                "exit_code": result["exit_code"],
                "guard_ok": result["guard_ok"],
                "stdout": result["stdout"],
                "stderr": result["stderr"],
            },
            indent=2,
        )
    )
    return 0 if result["guard_ok"] else result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
