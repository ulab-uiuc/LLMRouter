import torch
from llmrouter.models.base_trainer import BaseTrainer
from llmrouter.utils import save_model, load_model
import os

class KNNRouterTrainer(BaseTrainer):
    """
    KNNRouterTrainer
    ------------------
    A simple example trainer for KNNRouter.

    This version defines its own __init__() method without requiring any external parameters.
    It sets default attributes internally and can be extended for customized logic.
    """
    def __init__(self, router, optimizer=None, device="cpu"):
        super().__init__(router=router, optimizer=optimizer, device=device)

        self.query_embedding_list = router.query_embedding_list
        self.model_name_list = router.model_name_list

        project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))

        self.ini_model_path = os.path.join(project_root, router.cfg["model_path"]["ini_model_path"])
        self.save_model_path = os.path.join(project_root, router.cfg["model_path"]["save_model_path"])

        self.model = router.knn_model

        print("[KNNRouterTrainer] Initialized with router.")

    def train(self):
        """
        Example placeholder training function for KNNRouterTrainer.
        """
        if os.path.exists(self.ini_model_path) and self.ini_model_path.endswith(".pkl"):
            self.model = load_model(self.ini_model_path)

        self.model.fit(self.query_embedding_list, self.model_name_list)
        save_model(self.model, self.save_model_path)

    def update(self, routing_rows, query_embeddings=None):
        """
        Add new feedback to the kNN memory, refit and save.

        The best model per new query (as in training) is appended to the stored
        memory (``query_embedding_list`` / ``model_name_list``). If the
        hyperparameter ``online_max_memory`` is set, only the most recent
        entries are kept. ``embedding_id`` indexes into ``query_embeddings``
        when given, otherwise into ``router.query_embedding_data``.

        After the call, ``self.model`` is the refitted KNeighborsClassifier and
        the same estimator is saved to ``save_model_path``, which the router
        reloads on every route call.
        """
        best = self._best_rows(self._feedback_frame(routing_rows))
        embeddings = self._lookup_embeddings(best["embedding_id"], query_embeddings)

        self.query_embedding_list = list(self.query_embedding_list) + list(embeddings.numpy())
        self.model_name_list = list(self.model_name_list) + best["model_name"].tolist()

        max_memory = self.router.cfg["hparam"].get("online_max_memory")
        if max_memory:
            n_neighbors = self.model.get_params()["n_neighbors"]
            if max_memory < n_neighbors:
                raise ValueError(
                    f"online_max_memory ({max_memory}) must be >= n_neighbors ({n_neighbors})"
                )
            self.query_embedding_list = self.query_embedding_list[-max_memory:]
            self.model_name_list = self.model_name_list[-max_memory:]

        self.model.fit(self.query_embedding_list, self.model_name_list)
        save_model(self.model, self.save_model_path)




