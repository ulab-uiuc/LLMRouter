"""Pytest collection guard for optional heavy dependencies.

The LLMRouter test suite mixes lightweight unit tests with modules that import
optional deps (torch, fastapi, httpx, ...).  Without this file, pytest fails to
even *collect* the suite when those deps are not installed, because the failure
happens at import time inside the test module.

This file hides only the modules whose missing import would crash collection,
so a bare ``pip install llmrouter`` + ``pytest tests/`` works without pulling
torch or a web framework.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

TESTS = Path(__file__).parent


def _missing(dep: str) -> bool:
    return importlib.util.find_spec(dep) is None


collect_ignore: list[str] = []

# torch is required by llmrouter.models (meta_router etc.).  Whole directories
# of router model tests import it transitively, so gate them as units.
if _missing("torch"):
    for sub in ("test_gnosis_latent_router.py", "test_llmjudgerouter.py",
                "test_mhlc_training.py", "test_llmmultiroundrouter_decomposition.py",
                "test_racerrouter_cli.py", "test_mhlc_inference.py",
                "test_racerrouter_conversion.py", "test_racerrouter_data.py",
                "test_racerrouter_inference.py", "test_racerrouter_objective.py",
                "test_racerrouter_training.py", "test_gsm8k_score.py"):
        collect_ignore.append(str(TESTS / sub))
    for subdir in ("inference_test", "train_test"):
        collect_ignore.append(str(TESTS / subdir))

# Server-side tests need the HTTP stack.
if _missing("fastapi"):
    for sub in ("test_codex_responses_api.py", "test_openclaw_http_tool_calls.py"):
        collect_ignore.append(str(TESTS / sub))

if _missing("httpx"):
    collect_ignore.append(str(TESTS / "test_serve_streaming.py"))
