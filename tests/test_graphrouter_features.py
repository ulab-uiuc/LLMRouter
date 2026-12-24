"""GraphRouter must build the same node features at inference as in training."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
yaml = pytest.importorskip("yaml")

import llmrouter.models.graphrouter.router as graphrouter_module  # noqa: E402
from llmrouter.models.graphrouter.router import GraphRouter  # noqa: E402

MODELS = ["small-7b", "mid-13b", "large-70b"]
DIM = 8


@pytest.fixture
def config_path(tmp_path):
    rows = [
        {"query": f"q{q}", "model_name": m, "performance": float((q + j) % 3 == 0), "embedding_id": q}
        for q in range(6)
        for j, m in enumerate(MODELS)
    ]
    (tmp_path / "train.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    torch.manual_seed(0)
    torch.save(torch.randn(6, DIM) * 0.3, tmp_path / "emb.pt")
    llm_embeddings = {
        m: {"embedding": [float(i * DIM + k) for k in range(DIM)]} for i, m in enumerate(MODELS)
    }
    (tmp_path / "llm_emb.json").write_text(json.dumps(llm_embeddings))
    (tmp_path / "llm.json").write_text(json.dumps({m: {"size": "7B"} for m in MODELS}))
    cfg = {
        "data_path": {
            "routing_data_train": str(tmp_path / "train.jsonl"),
            "query_embedding_data": str(tmp_path / "emb.pt"),
            "llm_data": str(tmp_path / "llm.json"),
            "llm_embedding_data": str(tmp_path / "llm_emb.json"),
        },
        "model_path": {
            "save_model_path": str(tmp_path / "g.pt"),
            "load_model_path": str(tmp_path / "g.pt"),
        },
        "hparam": {"hidden_dim": 4},
    }
    path = tmp_path / "graphrouter.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return str(path)


def test_llm_features_come_from_llm_embedding_data(config_path):
    first = GraphRouter(config_path)
    second = GraphRouter(config_path)

    np.testing.assert_allclose(first.llm_embedding, second.llm_embedding)
    # Embeddings are MinMax-scaled per column; rows are increasing, so model i maps to i / 2.
    expected = np.repeat(np.array([[0.0], [0.5], [1.0]]), DIM, axis=1)
    np.testing.assert_allclose(first.llm_embedding, expected)


def test_inference_uses_training_query_scaler(config_path, monkeypatch):
    router = GraphRouter(config_path)
    raw_train = router.query_embedding_data[0].numpy()
    captured = {}

    def fake_predict(data):
        captured["query_features"] = data.query_features.cpu().numpy()
        return torch.zeros(data.query_features.shape[0], dtype=torch.long)

    monkeypatch.setattr(graphrouter_module, "get_longformer_embedding", lambda text: torch.from_numpy(raw_train))
    monkeypatch.setattr(router.gnn_predictor, "predict", fake_predict)

    router.route_single({"query": "same text as training query q0"})

    # A query identical to training query q0 must get q0's training features.
    np.testing.assert_allclose(captured["query_features"][-1], router.query_embedding_list[0], atol=1e-6)
