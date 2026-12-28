import os
import math
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from llmrouter.models.base_trainer import BaseTrainer
from llmrouter.utils import save_model, load_model


def compute_elo_mle(
    df: pd.DataFrame,
    SCALE: float = 400.0,
    BASE: float = 10.0,
    INIT_RATING: float = 1000.0,
):
    """
    Compute Elo scores via logistic regression MLE.
    """
    models = pd.concat([df["model_a"], df["model_b"]]).unique()
    idx_map = pd.Series(np.arange(len(models)), index=models)

    n = df.shape[0]
    p = len(models)

    X = np.zeros((n, p))
    X[np.arange(n), idx_map[df["model_a"]]] = +math.log(BASE)
    X[np.arange(n), idx_map[df["model_b"]]] = -math.log(BASE)

    Y = np.zeros(n)
    Y[df["winner"] == "model_a"] = 1
    Y[df["winner"] == "model_b"] = 0

    lr = LogisticRegression(fit_intercept=False, penalty=None, solver="lbfgs")
    lr.fit(X, Y)

    elo = SCALE * lr.coef_[0] + INIT_RATING
    return pd.Series(elo, index=models).sort_values(ascending=False)


class EloRouterTrainer(BaseTrainer):
    """
    Train EloRouter by building pairwise battles and estimating Elo scores.
    """

    def __init__(self, router, optimizer=None, device="cpu"):
        super().__init__(router=router, optimizer=optimizer, device=device)

        self.router = router
        self.routing_df = router.routing_data_train.reset_index(drop=True)

        project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        self.save_model_path = os.path.join(
            project_root, router.cfg["model_path"]["save_model_path"]
        )

        self.elo_scores = None  # set by train() / update()
        self.elo_k = (router.cfg.get("hparam") or {}).get("elo_k", 32.0)

        print("[EloRouterTrainer] Initialized.")

    # ---------------------------------------------------------
    # Build symmetric battles (forward + reverse)
    # ---------------------------------------------------------
    def _build_battles(self) -> pd.DataFrame:
        """
        Build balanced pairwise battles:
            winner vs loser → label = 1
            loser  vs winner → label = 0
        This ensures LogisticRegression has 2 classes.

        Every model with the best performance on a query is a winner, and
        beats every model with a lower performance. Models with the same
        performance do not battle, so a query on which all models tie adds
        no battles.
        """
        battles = []
        grouped = self.routing_df.groupby("query")

        for q, df in grouped:
            best_perf = df["performance"].max()
            winners = df.loc[df["performance"] == best_perf, "model_name"]
            losers = df.loc[df["performance"] < best_perf, "model_name"]

            for winner in winners:
                for loser in losers:
                    # Forward: winner beats loser
                    battles.append({
                        "model_a": winner,
                        "model_b": loser,
                        "winner": "model_a"
                    })

                    # Reverse: loser loses to winner
                    battles.append({
                        "model_a": loser,
                        "model_b": winner,
                        "winner": "model_b"
                    })

        return pd.DataFrame(battles, columns=["model_a", "model_b", "winner"])

    # ---------------------------------------------------------
    # Train
    # ---------------------------------------------------------
    def train(self):
        battles_df = self._build_battles()

        if battles_df.empty:
            raise ValueError("[EloRouterTrainer] Empty battle table.")

        elo_scores = compute_elo_mle(battles_df)
        self.elo_scores = elo_scores

        save_model(elo_scores, self.save_model_path)
        print(f"[EloRouterTrainer] Saved Elo scores to: {self.save_model_path}")

    # ---------------------------------------------------------
    # Incremental update
    # ---------------------------------------------------------
    def update(self, routing_rows, query_embeddings=None):
        """
        Sequential K-factor Elo update from new feedback, then save.

        Elo is query independent: the router always picks the single model
        with the highest global rating, so ``query_embeddings`` is ignored.
        For each new query (in arrival order) the best model wins one battle
        against every other model on that query, and both ratings move by
        ``elo_k`` x (1 - expected win probability of the winner). ``elo_k``
        comes from the hyperparameters (default 32). Models without a rating
        start at 1000. The new rows are also appended to ``routing_df`` so a
        later ``train()`` refits on everything seen.

        Starts from ``self.elo_scores`` (set by ``train()``), or from the
        ratings saved at ``save_model_path`` on a fresh trainer. After the
        call, ``self.elo_scores`` holds the updated ratings (pd.Series, highest
        first), the same object is saved to ``save_model_path``, and
        ``router.model_loaded`` is reset so the router reloads them; any other
        live EloRouter instance caches its ratings and needs the same reset.
        """
        if self.elo_scores is None:
            self.elo_scores = load_model(self.save_model_path)
        ratings = {m: float(r) for m, r in dict(self.elo_scores).items()}

        rows = self._feedback_frame(routing_rows)
        for _, df in rows.groupby("query", sort=False):
            winner = df.loc[df["performance"].idxmax(), "model_name"]
            for loser in df["model_name"]:
                if loser == winner:
                    continue
                r_win = ratings.setdefault(winner, 1000.0)
                r_lose = ratings.setdefault(loser, 1000.0)
                expected_win = 1.0 / (1.0 + 10.0 ** ((r_lose - r_win) / 400.0))
                delta = self.elo_k * (1.0 - expected_win)
                ratings[winner] = r_win + delta
                ratings[loser] = r_lose - delta

        self.routing_df = pd.concat([self.routing_df, rows], ignore_index=True)
        self.elo_scores = pd.Series(ratings).sort_values(ascending=False)

        save_model(self.elo_scores, self.save_model_path)
        self.router.model_loaded = False
        print(f"[EloRouterTrainer] Updated Elo scores saved to: {self.save_model_path}")


