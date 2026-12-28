import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock

API_CALLING = Path(__file__).parents[1] / "llmrouter" / "utils" / "api_calling.py"

REQUEST = {
    "api_endpoint": "https://example.com/v1",
    "query": "hi",
    "model_name": "test-model",
    "api_name": "test-model",
}


def test_call_api_passes_max_retries(monkeypatch):
    litellm = MagicMock()
    monkeypatch.setitem(sys.modules, "litellm", litellm)
    monkeypatch.setitem(sys.modules, "transformers", MagicMock())

    spec = importlib.util.spec_from_file_location("api_calling", API_CALLING)
    api_calling = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api_calling)

    api_calling.call_api(REQUEST, api_keys_env="key", max_retries=5)
    assert litellm.completion.call_args.kwargs["max_retries"] == 5

    api_calling.call_api(REQUEST, api_keys_env="key")
    assert litellm.completion.call_args.kwargs["max_retries"] == 3
