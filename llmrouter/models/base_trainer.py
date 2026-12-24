from abc import ABC, abstractmethod
from typing import Any
import pandas as pd
import torch


class BaseTrainer(ABC):
    """
    BaseTrainer (Abstract Class)
    ----------------------------
    Defines a unified interface for all router trainers.

    Each subclass should implement its own:
        - `loss_func()`: defines the loss computation logic.
        - `train()`: defines the training loop.

    Trainers that support incremental adaptation also override `update()`.
    """

    def __init__(
        self,
        router: torch.nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        device: str = "cuda",
        **kwargs: Any,
    ):
        """
        Initialize the base trainer.

        Args:
            router (nn.Module):
                A router model (e.g., MetaRouter subclass instance).
            optimizer (torch.optim.Optimizer | None):
                Optional optimizer. If None, the subclass may define one.
            device (str):
                Device to place the model (e.g., "cuda", "cpu").
            **kwargs:
                Extra keyword arguments for future extensions.
        """
        self.router = router
        self.optimizer = optimizer
        self.device = device
        self.kwargs = kwargs

    # ------------------------------------------------------------------
    # Abstract methods (must be implemented in subclasses)
    # ------------------------------------------------------------------

    def loss_func(self, outputs: Any, batch: Any) -> torch.Tensor:
        """
        Compute task-specific loss.

        Subclasses must implement this method.
        """
        raise NotImplementedError("Subclasses must implement loss_func()")

    @abstractmethod
    def train(self, dataloader: Any = None):
        """
        Define the full training loop.

        Subclasses must implement this method.

        Args:
            dataloader (Any, optional):
                Optional dataloader for training data. Some trainers
                may use data from the router itself instead.
        """
        pass

    def update(self, routing_rows: Any, query_embeddings: Any = None):
        """
        Adapt a trained router from new feedback rows without full retraining.

        Args:
            routing_rows (pd.DataFrame | list[dict]):
                New feedback in the ``routing_data_train`` schema: one row per
                (query, model) pair with at least ``query``, ``model_name``,
                ``performance`` and ``embedding_id``.
            query_embeddings (Any, optional):
                Embedding store indexed by the rows' ``embedding_id`` (tensor,
                list or dict). If None, ``router.query_embedding_data`` is used.

        Implementations keep the updated estimator in memory on the trainer
        and persist it to ``save_model_path`` the same way ``train()`` does.
        Trainers without an incremental update raise NotImplementedError.
        """
        raise NotImplementedError(
            f"{type(self).__name__}: no incremental update; use periodic retraining"
        )

    # ------------------------------------------------------------------
    # Helpers for update()
    # ------------------------------------------------------------------

    @staticmethod
    def _feedback_frame(routing_rows: Any) -> pd.DataFrame:
        """Return feedback rows as a DataFrame with a unique index."""
        return pd.DataFrame(routing_rows).reset_index(drop=True)

    @staticmethod
    def _best_rows(rows: pd.DataFrame) -> pd.DataFrame:
        """Best-performing row per query, in order of first appearance."""
        return rows.loc[
            rows.groupby("query", sort=False)["performance"].idxmax()
        ].reset_index(drop=True)

    def _lookup_embeddings(self, embedding_ids, query_embeddings: Any = None) -> torch.Tensor:
        """Stack the embeddings for ``embedding_ids`` into a float tensor."""
        store = query_embeddings
        if store is None:
            store = getattr(self.router, "query_embedding_data", None)
        if store is None:
            raise ValueError(
                f"{type(self).__name__}.update(): no embeddings; pass query_embeddings"
            )
        return torch.stack(
            [torch.as_tensor(store[int(i)]).float() for i in embedding_ids]
        )



