import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from llmrouter.models.base_trainer import BaseTrainer
from llmrouter.utils import save_model, load_model
from .router import MLPClassifierNN


class MLPTrainer(BaseTrainer):
    """
    MLPTrainer
    ------------------
    A trainer class for MLPRouter using PyTorch.
    Supports CUDA acceleration.
    """

    def __init__(self, router, optimizer=None, device="cpu"):
        super().__init__(router=router, optimizer=optimizer, device=device)

        self.device = device
        self._weights_ready = False
        self.router = router

        # Training data from router
        self.query_embeddings = router.query_embedding_list  # Already a tensor
        self.label_indices = router.label_indices

        # Model configuration
        self.input_dim = router.input_dim
        self.num_classes = router.num_classes
        self.hparam = router.hparam

        # Paths
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        self.ini_model_path = os.path.join(project_root, router.cfg["model_path"]["ini_model_path"])
        self.save_model_path = os.path.join(project_root, router.cfg["model_path"]["save_model_path"])

        # Build model
        hidden_layer_sizes = self.hparam.get("hidden_layer_sizes", [128, 64])
        activation = self.hparam.get("activation", "relu")
        self.model = MLPClassifierNN(
            input_dim=self.input_dim,
            hidden_layer_sizes=hidden_layer_sizes,
            num_classes=self.num_classes,
            activation=activation
        ).to(device)

        # Training hyperparameters
        self.lr = self.hparam.get("lr", self.hparam.get("learning_rate_init", 0.001))
        self.epochs = self.hparam.get("epochs", self.hparam.get("max_iter", 100))
        self.batch_size = self.hparam.get("batch_size", 32)
        self.weight_decay = self.hparam.get("alpha", 0.0001)  # L2 regularization

        # Optimizer
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay
        )

        print(f"[MLPTrainer] Initialized on device: {device}")
        print(f"[MLPTrainer] Model: {hidden_layer_sizes}, lr={self.lr}, epochs={self.epochs}, batch_size={self.batch_size}")

    def train(self):
        """
        Train the MLP model using PyTorch.
        """
        # Load initial model if exists
        if self.ini_model_path and os.path.exists(self.ini_model_path) and self.ini_model_path.endswith(".pkl"):
            try:
                state_dict = load_model(self.ini_model_path)
                if isinstance(state_dict, dict) and any(k.startswith("layers") for k in state_dict.keys()):
                    self.router._validate_class_count(state_dict)
                    self.model.load_state_dict(state_dict)
                    self._weights_ready = True
                    print(f"[MLPTrainer] Loaded initial model from {self.ini_model_path}")
            except Exception as e:
                print(f"[MLPTrainer] Could not load initial model: {e}")

        # Prepare data
        X = self.query_embeddings.float().to(self.device)
        y = self.label_indices.to(self.device)

        dataset = TensorDataset(X, y)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        # Loss function
        criterion = nn.CrossEntropyLoss()

        # Training loop
        self.model.train()
        for epoch in range(self.epochs):
            epoch_losses = []

            for batch_X, batch_y in dataloader:
                self.optimizer.zero_grad()

                # Forward pass
                logits = self.model(batch_X)
                loss = criterion(logits, batch_y)

                # Backward pass
                loss.backward()
                self.optimizer.step()

                epoch_losses.append(loss.item())

            avg_loss = np.mean(epoch_losses)

            # Print progress every 10 epochs or at the end
            if (epoch + 1) % 10 == 0 or epoch == self.epochs - 1:
                # Calculate accuracy
                self.model.eval()
                with torch.no_grad():
                    predictions = self.model.predict(X)
                    accuracy = (predictions == y).float().mean().item()
                self.model.train()

                print(f"[MLPTrainer] Epoch {epoch+1}/{self.epochs} - Loss={avg_loss:.6f}, Accuracy={accuracy:.4f}")

        self._weights_ready = True

        # Save model
        os.makedirs(os.path.dirname(self.save_model_path), exist_ok=True)
        save_model(self.model.state_dict(), self.save_model_path)
        print(f"[MLPTrainer] Model saved to {self.save_model_path}")

    def update(self, routing_rows, query_embeddings=None):
        """
        Fine-tune the MLP on new feedback plus replayed earlier rows, then save.

        The best model per new query becomes its label (as in training). The
        model trains for ``online_epochs`` epochs (default 5, learning rate
        ``online_lr``, default ``lr``) on the new rows plus a random sample of
        ``replay_ratio`` x (number of new rows) earlier rows (default 1.0) from
        the replay buffer, which starts as the training set and grows with each
        update (``query_embeddings`` / ``label_indices``). ``embedding_id``
        indexes into ``query_embeddings`` when given, otherwise into
        ``router.query_embedding_data``. Every label must be in the router's
        candidate pool (``router.model_to_idx``).

        Training continues from ``self.model``, the in-memory network; on a
        fresh trainer, weights are loaded from ``save_model_path`` if present,
        otherwise a ValueError requests training or a checkpoint first. After the
        call, ``self.model`` holds the updated weights and its state dict is
        saved to ``save_model_path``, which the router reloads on every route
        call.
        """
        best = self._best_rows(self._feedback_frame(routing_rows))
        unknown = sorted(set(best["model_name"]) - set(self.router.model_to_idx))
        if unknown:
            raise ValueError(
                f"[MLPTrainer] update(): models not in the candidate pool: {unknown}; "
                "enable include_pool_models before training to learn unseen winners"
            )

        if not self._weights_ready:
            if not os.path.isfile(self.save_model_path):
                raise ValueError("call train() or provide a checkpoint at save_model_path first")
            state_dict = load_model(self.save_model_path)
            self.router._validate_class_count(state_dict)
            self.model.load_state_dict(state_dict)
            self._weights_ready = True

        X_new = self._lookup_embeddings(best["embedding_id"], query_embeddings)
        y_new = torch.tensor([self.router.model_to_idx[m] for m in best["model_name"]], dtype=torch.long)

        epochs = self.hparam.get("online_epochs", 5)
        replay_ratio = self.hparam.get("replay_ratio", 1.0)
        lr = self.hparam.get("online_lr", self.lr)

        n_replay = min(int(round(replay_ratio * len(y_new))), len(self.label_indices))
        replay_idx = torch.randperm(len(self.label_indices))[:n_replay]
        X = torch.cat([X_new, self.query_embeddings[replay_idx].float()])
        y = torch.cat([y_new, self.label_indices[replay_idx]])

        dataloader = DataLoader(
            TensorDataset(X.to(self.device), y.to(self.device)),
            batch_size=self.batch_size,
            shuffle=True,
        )
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=self.weight_decay)
        criterion = nn.CrossEntropyLoss()

        self.model.train()
        for _ in range(epochs):
            for batch_X, batch_y in dataloader:
                optimizer.zero_grad()
                loss = criterion(self.model(batch_X), batch_y)
                loss.backward()
                optimizer.step()

        # New rows join the replay buffer for later updates (and train()/evaluate())
        self.query_embeddings = torch.cat([self.query_embeddings.float(), X_new])
        self.label_indices = torch.cat([self.label_indices, y_new])

        save_model(self.model.state_dict(), self.save_model_path)
        print(f"[MLPTrainer] Updated on {len(y_new)} new + {n_replay} replayed rows; saved to {self.save_model_path}")

    def evaluate(self):
        """
        Evaluate the model on training data.
        """
        self.model.eval()
        X = self.query_embeddings.float().to(self.device)
        y = self.label_indices.to(self.device)

        with torch.no_grad():
            predictions = self.model.predict(X)
            accuracy = (predictions == y).float().mean().item()

        print(f"[MLPTrainer] Training Accuracy: {accuracy:.4f}")
        return accuracy
