"""Tests for the fallback-chain counters behind GET /stats.

The unit tests need no optional deps; the endpoint test skips without fastapi.
"""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "openclaw_router"))

from fallback_stats import FallbackStats  # noqa: E402


def test_counts_primary_fallback_and_total_failure():
    s = FallbackStats()
    chain = ["big", "small", "tiny"]
    s.record(chain, failed=[], served_by="big")
    s.record(chain, failed=["big"], served_by="small")
    s.record(chain, failed=["big", "small"], served_by="tiny")
    s.record(chain, failed=["big", "small", "tiny"], served_by=None)

    snap = s.snapshot()
    assert snap["requests"] == 4
    assert snap["served_by_primary"] == 1
    assert snap["served_by_fallback"] == 2
    assert snap["failed_all_candidates"] == 1
    assert snap["fallback_rescue_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert snap["models"]["big"] == {"attempts": 4, "failures": 3, "served": 1, "failure_rate": 0.75}
    assert snap["models"]["tiny"]["served"] == 1
    assert snap["rescues"] == {"big -> small": 1, "big -> tiny": 1}


def test_empty_stats_have_no_rescue_rate():
    snap = FallbackStats().snapshot()
    assert snap["requests"] == 0
    assert snap["fallback_rescue_rate"] is None
    assert snap["models"] == {}


def test_stats_endpoint_reports_a_rescued_request():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from openclaw_router.config import LLMConfig, MediaConfig, OpenClawConfig, RouterConfig
    from openclaw_router.server import LLMBackend, create_app

    def llm(name):
        return LLMConfig(name=name, provider="mock", model_id=name, base_url="https://example.test/v1")

    config = OpenClawConfig(
        router=RouterConfig(strategy="random", fallback_models=["backup"]),
        media=MediaConfig(enabled=False),
        llms={"primary": llm("primary"), "backup": llm("backup")},
    )

    async def fake_call(self, model, *args, **kwargs):
        if model == "primary":
            raise RuntimeError("provider down")
        return {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}

    with patch.object(LLMBackend, "call", fake_call):
        client = TestClient(create_app(config=config))
        resp = client.post("/v1/chat/completions", json={
            "model": "primary", "messages": [{"role": "user", "content": "hi"}],
        })
        assert resp.status_code == 200
        assert resp.json()["model"] == "backup"

        stats = client.get("/stats").json()

    assert stats["fallback_models"] == ["backup"]
    assert stats["requests"] == 1
    assert stats["served_by_fallback"] == 1
    assert stats["rescues"] == {"primary -> backup": 1}
    assert stats["models"]["primary"]["failure_rate"] == 1.0
