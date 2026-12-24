"""RouterDC score vectors must use one model order for every sample."""
import json

import pytest

torch = pytest.importorskip("torch")

from llmrouter.models.routerdc.dcdata_utils import preprocess_data  # noqa: E402
from llmrouter.models.routerdc.dcdataset import DCDataset  # noqa: E402


class _Tokens(dict):
    __getattr__ = dict.__getitem__


class _FakeTokenizer:
    def __call__(self, text, **kwargs):
        return _Tokens(input_ids=torch.zeros(1, 4, dtype=torch.long),
                       attention_mask=torch.ones(1, 4, dtype=torch.long))


def _write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return str(path)


def test_score_vectors_share_model_order(tmp_path):
    # Same three models, but the rows for each query come in a different order.
    train = _write(tmp_path / "train.jsonl", [
        {"query": "q1", "model_name": "model-b", "performance": 1.0},
        {"query": "q1", "model_name": "model-a", "performance": 0.0},
        {"query": "q1", "model_name": "model-c", "performance": 0.0},
        {"query": "q2", "model_name": "model-c", "performance": 1.0},
        {"query": "q2", "model_name": "model-b", "performance": 0.0},
        {"query": "q2", "model_name": "model-a", "performance": 0.0},
    ])
    test = _write(tmp_path / "test.jsonl", [
        {"query": "q3", "model_name": "model-a", "performance": 1.0},
        {"query": "q3", "model_name": "model-c", "performance": 0.0},
        {"query": "q3", "model_name": "model-b", "performance": 0.0},
    ])

    train_ds = DCDataset(data=preprocess_data(train, add_cluster_id=False))
    test_ds = DCDataset(data=preprocess_data(test, add_cluster_id=False))
    train_ds.register_tokenizer(_FakeTokenizer())

    # Model indices predicted by the router are mapped back through test_ds.router_node.
    assert train_ds.router_node == test_ds.router_node

    # Each target vector must have its 1.0 at the column of the model that actually won.
    winners = {"q1": "model-b", "q2": "model-c"}
    for i, sample in enumerate(train_ds.data):
        _, scores, _, _ = train_ds[i]
        assert train_ds.router_node[int(torch.argmax(scores))] == winners[sample["question"]]
