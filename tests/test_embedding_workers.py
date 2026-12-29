import importlib.util
import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

DATA_PROCESSING = Path(__file__).parents[1] / "llmrouter" / "utils" / "data_processing.py"


def test_embedding_concurrency_is_limited(monkeypatch):
    embeddings = MagicMock()
    for name in ("numpy", "pandas", "torch"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    monkeypatch.setitem(sys.modules, "tqdm", MagicMock(tqdm=lambda items, **kwargs: items))
    monkeypatch.setitem(sys.modules, "utils", MagicMock(__path__=[]))
    monkeypatch.setitem(sys.modules, "utils.embeddings", embeddings)
    monkeypatch.setitem(sys.modules, "utils.tensor_utils", MagicMock())
    monkeypatch.setitem(sys.modules, "utils.dataframe_utils", MagicMock())

    lock = threading.Lock()
    running = 0
    peak = 0

    def embed(task):
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        time.sleep(0.01)
        with lock:
            running -= 1
        return task[0], task[1], True

    embeddings.parallel_embedding_task = embed

    spec = importlib.util.spec_from_file_location("utils.data_processing", DATA_PROCESSING)
    data_processing = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(data_processing)

    queries = [{"query": str(i)} for i in range(50)]
    results = data_processing.generate_embeddings_for_data(queries)

    assert results == [(i, str(i), True) for i in range(50)]
    assert peak <= 4
