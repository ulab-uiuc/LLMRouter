"""Incremental update() for the single-round routers, on synthetic offline data.

Two domains and three models: A is best on domain 1, B is best on domain 2.
Each router is trained on domain 1 only, then updated with domain 2 feedback.
"""

import json

import numpy as np
import pytest
import torch
import torch.nn as nn
import yaml

from llmrouter.models import (
    EloRouter,
    EloRouterTrainer,
    KNNRouter,
    KNNRouterTrainer,
    MFRouter,
    MFRouterTrainer,
    MLPRouter,
    MLPTrainer,
    SVMRouter,
    SVMRouterTrainer,
)
from llmrouter.models.base_trainer import BaseTrainer
from llmrouter.models.knnrouter import router as knn_module
from llmrouter.models.mfrouter import router as mf_module
from llmrouter.models.mlprouter import router as mlp_module

DIM = 8
N = 20  # queries per block
TRAIN_D1 = range(0, N)
FEEDBACK_D2 = range(N, 2 * N)
EVAL_D1 = range(2 * N, 3 * N)
EVAL_D2 = range(3 * N, 4 * N)
PERFORMANCE = {1: dict(A=0.9, B=0.5, C=0.1), 2: dict(A=0.2, B=0.9, C=0.3)}


@pytest.fixture(autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    np.random.seed(0)
    yield
    torch.set_num_threads(old)


def _vectors():
    rng = np.random.default_rng(0)
    vectors = rng.normal(0.0, 0.05, size=(4 * N, DIM))
    for block in (TRAIN_D1, EVAL_D1):
        vectors[list(block), 0] += 1.0
    for block in (FEEDBACK_D2, EVAL_D2):
        vectors[list(block), 1] += 1.0
    return torch.tensor(vectors, dtype=torch.float32)


VECTORS = _vectors()


def _rows(ids, domain, winners=None, id_offset=0):
    """Routing rows; ``winners`` maps a query id to a model that wins it instead."""
    rows = []
    for i in ids:
        for model, score in PERFORMANCE[domain].items():
            if winners and i in winners:
                score = 1.0 if model == winners[i] else 0.0
            rows.append(
                dict(query=f"q{i}", model_name=model, performance=score, embedding_id=i - id_offset)
            )
    return rows


def _config(tmp_path, hparam, llm_names=("A", "B", "C"), train_rows=None):
    torch.save(VECTORS, tmp_path / "embeddings.pt")
    rows = train_rows if train_rows is not None else _rows(TRAIN_D1, 1)
    (tmp_path / "train.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (tmp_path / "llm.json").write_text(json.dumps({m: {"model": m} for m in llm_names}))
    save_path = str(tmp_path / "router.pkl")
    config = dict(
        data_path=dict(
            routing_data_train=str(tmp_path / "train.jsonl"),
            query_embedding_data=str(tmp_path / "embeddings.pt"),
            llm_data=str(tmp_path / "llm.json"),
        ),
        model_path=dict(ini_model_path="", save_model_path=save_path, load_model_path=save_path),
        hparam=hparam,
    )
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return str(path)


def _share(router, module, monkeypatch, ids, model):
    """Fraction of queries that route_single() sends to ``model`` (reloads from disk)."""
    monkeypatch.setattr(module, "get_longformer_embedding", lambda text: VECTORS[int(text[1:])])
    picks = [router.route_single({"query": f"q{i}"})["model_name"] for i in ids]
    return sum(p == model for p in picks) / len(picks)


def test_base_trainer_update_raises():
    class PlainTrainer(BaseTrainer):
        def train(self):
            pass

    with pytest.raises(NotImplementedError, match="PlainTrainer: no incremental update"):
        PlainTrainer(router=nn.Identity()).update([])


def test_svm_update_raises(tmp_path):
    router = SVMRouter(_config(tmp_path, dict(kernel="linear")))
    with pytest.raises(NotImplementedError, match="SVMRouterTrainer"):
        SVMRouterTrainer(router).update(_rows(FEEDBACK_D2, 2))


def test_knn_update_moves_domain2_and_caps_memory(tmp_path, monkeypatch):
    hparam = dict(n_neighbors=3, n_jobs=1, online_max_memory=30)
    router = KNNRouter(_config(tmp_path, hparam))
    trainer = KNNRouterTrainer(router)
    trainer.train()
    assert _share(router, knn_module, monkeypatch, EVAL_D2, "B") == 0.0

    # Explicit embedding store with its own id space
    trainer.update(_rows(FEEDBACK_D2, 2, id_offset=N), query_embeddings=VECTORS[N : 2 * N])

    assert _share(router, knn_module, monkeypatch, EVAL_D2, "B") >= 0.8
    assert _share(router, knn_module, monkeypatch, EVAL_D1, "A") >= 0.8
    in_memory = trainer.model.predict(VECTORS[list(EVAL_D2)].numpy())
    assert (in_memory == "B").mean() >= 0.8
    # Cap keeps the 30 most recent entries: the last 10 warm-start queries + 20 new
    assert len(trainer.model_name_list) == 30 and trainer.model.n_samples_fit_ == 30
    assert trainer.model_name_list[:10] == ["A"] * 10
    assert trainer.model_name_list[10:] == ["B"] * 20


def test_knn_cap_below_k_raises(tmp_path):
    router = KNNRouter(_config(tmp_path, dict(n_neighbors=3, n_jobs=1, online_max_memory=2)))
    trainer = KNNRouterTrainer(router)
    trainer.train()
    with pytest.raises(ValueError, match="online_max_memory"):
        trainer.update(_rows(FEEDBACK_D2, 2))


MLP_HPARAM = dict(
    include_pool_models=True, hidden_layer_sizes=[16], lr=0.01, epochs=30, batch_size=8,
    online_epochs=30, online_lr=0.01, replay_ratio=1.0,
)


def test_mlp_update_predicts_model_that_never_won(tmp_path, monkeypatch):
    # Pool listed in a different order than the winners: winners keep index 0
    router = MLPRouter(_config(tmp_path, MLP_HPARAM, llm_names=("C", "B", "A")))
    assert router.model_to_idx == {"A": 0, "C": 1, "B": 2}
    assert router.num_classes == 3

    trainer = MLPTrainer(router)
    trainer.train()
    assert _share(router, mlp_module, monkeypatch, EVAL_D2, "B") == 0.0

    trainer.update(_rows(FEEDBACK_D2, 2))

    assert _share(router, mlp_module, monkeypatch, EVAL_D2, "B") >= 0.8
    assert _share(router, mlp_module, monkeypatch, EVAL_D1, "A") >= 0.8
    in_memory = trainer.model.predict(VECTORS[list(EVAL_D2)])
    assert (in_memory == router.model_to_idx["B"]).float().mean() >= 0.8
    assert len(trainer.label_indices) == 2 * N  # replay buffer grew


def test_mlp_pool_equal_to_winners_keeps_mapping(tmp_path):
    router = MLPRouter(_config(tmp_path, MLP_HPARAM, llm_names=("A",)))
    assert router.model_to_idx == {"A": 0} and router.num_classes == 1
    trainer = MLPTrainer(router)
    with pytest.raises(ValueError, match="candidate pool"):
        trainer.update(_rows(FEEDBACK_D2, 2))


def test_mf_update_moves_domain2(tmp_path, monkeypatch):
    hparam = dict(
        latent_dim=8, text_dim=DIM, lr=0.05, epochs=30, batch_size=16,
        online_epochs=30, online_lr=0.05, replay_ratio=1.0,
    )
    router = MFRouter(_config(tmp_path, hparam))
    trainer = MFRouterTrainer(router)
    trainer.train()
    n_pairs = len(trainer.pairs)
    assert _share(router, mf_module, monkeypatch, EVAL_D2, "B") < 0.5

    trainer.update(_rows(FEEDBACK_D2, 2))

    assert _share(router, mf_module, monkeypatch, EVAL_D2, "B") >= 0.8
    assert _share(router, mf_module, monkeypatch, EVAL_D1, "A") >= 0.8
    with torch.no_grad():
        scores = torch.stack(
            [trainer.model.score_all(trainer.model.project_text(VECTORS[i])) for i in EVAL_D2]
        )
    assert (scores.argmax(dim=1) == router.model_to_idx["B"]).float().mean() >= 0.8
    assert len(trainer.pairs) == n_pairs + 2 * N  # two losers per new query


def test_elo_update_changes_global_best(tmp_path):
    # Domain 1 is not perfectly separable so the MLE ratings stay finite
    winners = {0: "B", 1: "B", 2: "B", 3: "B", 4: "C", 5: "C"}
    path = _config(tmp_path, dict(elo_k=32), train_rows=_rows(TRAIN_D1, 1, winners=winners))
    router = EloRouter(path)
    trainer = EloRouterTrainer(router)
    trainer.train()
    assert trainer.elo_scores.index[0] == "A"
    assert router.route_single({"query": "q0"})["model_name"] == "A"

    trainer.update(_rows(FEEDBACK_D2, 2))

    assert trainer.elo_scores.index[0] == "B"
    assert router.route_single({"query": "q0"})["model_name"] == "B"
    assert EloRouter(path).route_single({"query": "q0"})["model_name"] == "B"
    assert len(trainer.routing_df) == 3 * 2 * N


@pytest.mark.parametrize("include_pool_models", [None, False])
def test_mlp_default_preserves_winner_classes_and_checkpoint(tmp_path, include_pool_models):
    hparam = {k: v for k, v in MLP_HPARAM.items() if k != "include_pool_models"}
    if include_pool_models is not None:
        hparam["include_pool_models"] = include_pool_models
    winners = {0: "B", 1: "C"}
    path = _config(tmp_path, hparam, llm_names=("C", "A", "B", "D"),
                   train_rows=_rows(TRAIN_D1, 1, winners=winners))
    router = MLPRouter(path)
    best = router.routing_data_train.loc[
        router.routing_data_train.groupby("query")["performance"].idxmax()]
    assert list(router.model_to_idx) == best["model_name"].unique().tolist()
    assert router.num_classes == 3
    trainer = MLPTrainer(router)
    trainer.train()
    router.load_model_path = router.cfg["model_path"]["load_model_path"]
    loaded, kind = router._load_mlp_model()
    assert kind == "pytorch"
    for key, value in trainer.model.state_dict().items():
        assert torch.equal(value, loaded.state_dict()[key])


def test_mlp_default_rejects_unseen_winner(tmp_path):
    router = MLPRouter(_config(tmp_path, {**MLP_HPARAM, "include_pool_models": False}))
    assert router.model_to_idx == {"A": 0}
    with pytest.raises(ValueError, match="enable include_pool_models"):
        MLPTrainer(router).update(_rows(FEEDBACK_D2, 2))


@pytest.mark.parametrize("saved_pool", [False, True])
def test_mlp_checkpoint_class_count_error(tmp_path, saved_pool):
    path = _config(tmp_path, {**MLP_HPARAM, "include_pool_models": saved_pool})
    MLPTrainer(MLPRouter(path)).train()
    path = _config(tmp_path, {**MLP_HPARAM, "include_pool_models": not saved_pool})
    router = MLPRouter(path)
    saved, expected = (3, 1) if saved_pool else (1, 3)
    with pytest.raises(RuntimeError, match=(
        f"checkpoint has {saved} classes but the router expects {expected}; "
        "retrain, or set include_pool_models to match how it was trained"
    )):
        router.route_single({"query": "q0"})


@pytest.mark.parametrize("kind", ["mlp", "mf"])
def test_fresh_update_requires_checkpoint(tmp_path, kind):
    router_cls, trainer_cls, hparam = (
        (MLPRouter, MLPTrainer, MLP_HPARAM) if kind == "mlp" else
        (MFRouter, MFRouterTrainer, dict(latent_dim=8, text_dim=DIM, epochs=2))
    )
    trainer = trainer_cls(router_cls(_config(tmp_path, hparam)))
    with pytest.raises(ValueError, match=r"call train\(\) or provide a checkpoint"):
        trainer.update(_rows(FEEDBACK_D2, 2))
    assert not (tmp_path / "router.pkl").exists()


@pytest.mark.parametrize("kind", ["mlp", "mf"])
def test_fresh_update_resumes_checkpoint(tmp_path, monkeypatch, kind):
    router_cls, trainer_cls, module, hparam = (
        (MLPRouter, MLPTrainer, mlp_module, MLP_HPARAM) if kind == "mlp" else
        (MFRouter, MFRouterTrainer, mf_module,
         dict(latent_dim=8, text_dim=DIM, epochs=10, lr=0.05, batch_size=16))
    )
    path = _config(tmp_path, hparam)
    original = trainer_cls(router_cls(path))
    original.train()
    saved = {k: v.clone() for k, v in original.model.state_dict().items()}
    before = _share(original.router, module, monkeypatch, EVAL_D2, "B")
    fresh = trainer_cls(router_cls(path))
    assert any(not torch.equal(v, fresh.model.state_dict()[k]) for k, v in saved.items())
    assert _share(fresh.router, module, monkeypatch, EVAL_D2, "B") == before
    # Inspect the actual network at its first training step, after checkpoint loading.
    checked = []
    def check_loaded(_optimizer, _args, _kwargs):
        if not checked:
            assert all(torch.equal(v, fresh.model.state_dict()[k]) for k, v in saved.items())
            checked.append(True)
    real_step = torch.optim.Adam.step
    def step(optimizer, *args, **kwargs):
        check_loaded(optimizer, args, kwargs)
        return real_step(optimizer, *args, **kwargs)
    monkeypatch.setattr(torch.optim.Adam, "step", step)
    fresh.update(_rows(FEEDBACK_D2, 2))
    assert checked and fresh._weights_ready
    assert any(not torch.equal(v, fresh.model.state_dict()[k]) for k, v in saved.items())
