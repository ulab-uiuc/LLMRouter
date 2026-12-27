"""EloRouter battles must not depend on the order of tied rows."""
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("sklearn")

from llmrouter.models.elorouter.trainer import EloRouterTrainer, compute_elo_mle  # noqa: E402


def _battles(rows):
    trainer = EloRouterTrainer.__new__(EloRouterTrainer)
    trainer.routing_df = pd.DataFrame(rows, columns=["query", "model_name", "performance"])
    return trainer._build_battles()


def _wins(battles):
    winners = battles.apply(lambda r: r["model_a"] if r["winner"] == "model_a" else r["model_b"], axis=1)
    return winners.value_counts().to_dict()


def test_tied_query_gives_no_battles():
    # Every model got the same score: nobody beat anybody.
    battles = _battles([
        ("q1", "model-a", 0.0),
        ("q1", "model-b", 0.0),
        ("q1", "model-c", 0.0),
        ("q2", "model-c", 1.0),
        ("q2", "model-a", 1.0),
        ("q2", "model-b", 1.0),
    ])
    assert battles.empty


def test_models_tied_for_best_both_beat_the_rest():
    battles = _battles([
        ("q1", "model-a", 1.0),
        ("q1", "model-b", 1.0),
        ("q1", "model-c", 0.0),
    ])
    # a and b each beat c (forward and reverse rows), and neither beats the other.
    assert _wins(battles) == {"model-a": 2, "model-b": 2}
    assert set(battles["model_a"]) | set(battles["model_b"]) == {"model-a", "model-b", "model-c"}


def test_elo_ranking_does_not_depend_on_row_order():
    # model-b is right on every query, model-a only on q1 and q2, model-c never.
    rows = []
    for q in range(10):
        rows += [
            (f"q{q}", "model-a", 1.0 if q < 2 else 0.0),
            (f"q{q}", "model-b", 1.0),
            (f"q{q}", "model-c", 0.0),
        ]
    for ordered in (rows, rows[::-1]):
        elo = compute_elo_mle(_battles(ordered))
        assert list(elo.index) == ["model-b", "model-a", "model-c"]
