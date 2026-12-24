import importlib.util
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock

EMBEDDINGS = Path(__file__).parents[1] / "llmrouter" / "utils" / "embeddings.py"


def test_model_loaded_once_across_threads(monkeypatch):
    transformers = MagicMock()
    transformers.AutoTokenizer.from_pretrained.side_effect = lambda name: time.sleep(0.1) or MagicMock()
    monkeypatch.setitem(sys.modules, "torch", MagicMock())
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    spec = importlib.util.spec_from_file_location("embeddings", EMBEDDINGS)
    embeddings = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(embeddings)

    with ThreadPoolExecutor(8) as pool:
        for future in [pool.submit(embeddings._init_model) for _ in range(8)]:
            future.result()

    assert transformers.AutoTokenizer.from_pretrained.call_count == 1
    assert transformers.AutoModel.from_pretrained.call_count == 1
