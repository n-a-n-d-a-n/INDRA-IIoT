"""Autoencoder anomaly detector for INDRA-IIoT.

PyTorch-based autoencoder trained on normal data. Anomaly score is
reconstruction error (MSE). Per-feature reconstruction error is also
available for explainability.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from src.models.base import BaseAnomalyDetector, ModelRegistry
from src.utils.seeding import set_global_seed


class AutoencoderNet(nn.Module):
    """Autoencoder neural network."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        latent_dim: int,
        activation: str = "relu",
        dropout: float = 0.1,
    ):
        super().__init__()

        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            encoder_layers.append(nn.Linear(prev_dim, h_dim))
            if activation == "relu":
                encoder_layers.append(nn.ReLU())
            elif activation == "leaky_relu":
                encoder_layers.append(nn.LeakyReLU(0.2))
            elif activation == "tanh":
                encoder_layers.append(nn.Tanh())
            else:
                encoder_layers.append(nn.ReLU())
            if dropout > 0:
                encoder_layers.append(nn.Dropout(dropout))
            prev_dim = h_dim
        encoder_layers.append(nn.Linear(prev_dim, latent_dim))
        self.encoder = nn.Sequential(*encoder_layers)

        # Decoder
        decoder_layers = []
        prev_dim = latent_dim
        for h_dim in reversed(hidden_dims):
            decoder_layers.append(nn.Linear(prev_dim, h_dim))
            if activation == "relu":
                decoder_layers.append(nn.ReLU())
            elif activation == "leaky_relu":
                decoder_layers.append(nn.LeakyReLU(0.2))
            elif activation == "tanh":
                decoder_layers.append(nn.Tanh())
            else:
                decoder_layers.append(nn.ReLU())
            if dropout > 0:
                decoder_layers.append(nn.Dropout(dropout))
            prev_dim = h_dim
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return x_recon

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class AutoencoderDetector(BaseAnomalyDetector):
    """Autoencoder for unsupervised anomaly detection using reconstruction error."""

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        random_state: int = 42,
        hidden_dims: List[int] = None,
        latent_dim: int = 16,
        epochs: int = 30,
        batch_size: int = 256,
        learning_rate: float = 0.001,
        weight_decay: float = 1e-5,
        activation: str = "relu",
        dropout: float = 0.1,
        early_stopping_patience: int = 5,
        validation_split: float = 0.1,
        device: str = "auto",
    ):
        super().__init__(name="autoencoder", config=config, random_state=random_state)

        self.hidden_dims = hidden_dims or [128, 64, 32]
        self.latent_dim = latent_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.activation = activation
        self.dropout = dropout
        self.early_stopping_patience = early_stopping_patience
        self.validation_split = validation_split

        # Device selection
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model_: Optional[AutoencoderNet] = None
        self.scaler_: Optional[Any] = None  # StandardScaler
        self._score_stats: Dict[str, float] = {}
        self._training_history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}

    def _prepare_data(self, X: np.ndarray, fit_scaler: bool = False) -> Tuple[torch.Tensor, Any]:
        """Prepare data: scale and convert to tensor."""
        from sklearn.preprocessing import StandardScaler

        if fit_scaler:
            self.scaler_ = StandardScaler()
            X_scaled = self.scaler_.fit_transform(X)
        else:
            X_scaled = self.scaler_.transform(X)

        return torch.FloatTensor(X_scaled).to(self.device), self.scaler_

    def fit(self, X: Union[pd.DataFrame, np.ndarray], y=None) -> "AutoencoderDetector":
        X_arr = self._prepare_input(X)
        self.set_feature_names(list(X.columns) if isinstance(X, pd.DataFrame) else [f"f{i}" for i in range(X_arr.shape[1])])

        set_global_seed(self.random_state)

        # Prepare data
        X_tensor, _ = self._prepare_data(X_arr, fit_scaler=True)

        # Train/val split
        n_samples = len(X_tensor)
        n_val = max(1, int(n_samples * self.validation_split))
        n_train = n_samples - n_val

        train_data = X_tensor[:n_train]
        val_data = X_tensor[n_train:]

        train_loader = DataLoader(TensorDataset(train_data), batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(TensorDataset(val_data), batch_size=self.batch_size, shuffle=False)

        # Initialize model
        input_dim = X_arr.shape[1]
        self.model_ = AutoencoderNet(
            input_dim=input_dim,
            hidden_dims=self.hidden_dims,
            latent_dim=self.latent_dim,
            activation=self.activation,
            dropout=self.dropout,
        ).to(self.device)

        criterion = nn.MSELoss(reduction="none")  # Per-sample, per-feature loss
        optimizer = optim.Adam(
            self.model_.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        # Training loop
        best_val_loss = float("inf")
        patience_counter = 0

        for epoch in range(self.epochs):
            # Train
            self.model_.train()
            train_losses = []
            for batch in train_loader:
                x = batch[0]
                optimizer.zero_grad()
                x_recon = self.model_(x)
                loss = criterion(x_recon, x).mean()
                loss.backward()
                optimizer.step()
                train_losses.append(loss.item())

            # Validate
            self.model_.eval()
            val_losses = []
            with torch.no_grad():
                for batch in val_loader:
                    x = batch[0]
                    x_recon = self.model_(x)
                    loss = criterion(x_recon, x).mean()
                    val_losses.append(loss.item())

            avg_train_loss = np.mean(train_losses)
            avg_val_loss = np.mean(val_losses)

            self._training_history["train_loss"].append(avg_train_loss)
            self._training_history["val_loss"].append(avg_val_loss)

            # Early stopping
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                # Save best model state
                best_state = {k: v.cpu().clone() for k, v in self.model_.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= self.early_stopping_patience:
                    break

        # Restore best model
        if "best_state" in locals():
            self.model_.load_state_dict(best_state)

        # Compute score statistics on training data
        self.model_.eval()
        with torch.no_grad():
            train_recon = self.model_(X_tensor[:n_train])
            train_errors = criterion(train_recon, X_tensor[:n_train]).mean(dim=1).cpu().numpy()

        self._score_stats = {
            "mean": float(train_errors.mean()),
            "std": float(train_errors.std()),
            "min": float(train_errors.min()),
            "max": float(train_errors.max()),
            "p95": float(np.percentile(train_errors, 95)),
            "p99": float(np.percentile(train_errors, 99)),
            "p1": float(np.percentile(train_errors, 1)),
        }

        self._training_stats = {
            "n_training_samples": n_train,
            "n_val_samples": n_val,
            "n_features": input_dim,
            "hidden_dims": self.hidden_dims,
            "latent_dim": self.latent_dim,
            "epochs_trained": len(self._training_history["train_loss"]),
            "final_train_loss": self._training_history["train_loss"][-1],
            "final_val_loss": self._training_history["val_loss"][-1],
            "best_val_loss": float(best_val_loss),
            "score_stats": self._score_stats,
            "device": str(self.device),
        }

        self.is_fitted = True
        return self

    def _raw_scores(self, X_tensor: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        """Return (per-sample MSE, per-feature MSE)."""
        self.model_.eval()
        with torch.no_grad():
            x_recon = self.model_(X_tensor)
            # Per-feature squared error
            per_feature = ((x_recon - X_tensor) ** 2).cpu().numpy()
            # Per-sample MSE
            per_sample = per_feature.mean(axis=1)
        return per_sample, per_feature

    def score_samples(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Return normalized per-sample anomaly scores in [0, 1] range."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before scoring")

        X_arr = self._prepare_input(X)
        X_tensor, _ = self._prepare_data(X_arr, fit_scaler=False)
        per_sample, _ = self._raw_scores(X_tensor)

        # Percentile normalization
        p1 = self._score_stats.get("p1", per_sample.min())
        p99 = self._score_stats.get("p99", per_sample.max())

        normalized = (per_sample - p1) / (p99 - p1 + 1e-8)
        return np.clip(normalized, 0.0, 1.0)

    def score_samples_per_feature(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Return per-feature reconstruction error for explainability.

        Returns array of shape (n_samples, n_features).
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before scoring")

        X_arr = self._prepare_input(X)
        X_tensor, _ = self._prepare_data(X_arr, fit_scaler=False)
        _, per_feature = self._raw_scores(X_tensor)
        return per_feature

    def _default_threshold(self) -> float:
        return 0.95

    def predict(self, X: Union[pd.DataFrame, np.ndarray], threshold: float = None) -> np.ndarray:
        scores = self.score_samples(X)
        if threshold is None:
            threshold = self._default_threshold()
        return (scores > threshold).astype(int)

    def get_latent_representation(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Get latent space representations (for drift detection, etc.)."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted first")

        X_arr = self._prepare_input(X)
        X_tensor, _ = self._prepare_data(X_arr, fit_scaler=False)

        self.model_.eval()
        with torch.no_grad():
            z = self.model_.encode(X_tensor).cpu().numpy()
        return z

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        torch.save(self.model_.state_dict(), os.path.join(path, "autoencoder_model.pt"))
        joblib.dump(self.scaler_, os.path.join(path, "autoencoder_scaler.joblib"))

        meta = {
            "name": self.name,
            "config": self.config,
            "random_state": self.random_state,
            "feature_names": self.feature_names,
            "training_stats": self._training_stats,
            "score_stats": self._score_stats,
            "training_history": self._training_history,
            "hyperparameters": {
                "hidden_dims": self.hidden_dims,
                "latent_dim": self.latent_dim,
                "epochs": self.epochs,
                "batch_size": self.batch_size,
                "learning_rate": self.learning_rate,
                "weight_decay": self.weight_decay,
                "activation": self.activation,
                "dropout": self.dropout,
                "early_stopping_patience": self.early_stopping_patience,
                "validation_split": self.validation_split,
            },
        }
        with open(os.path.join(path, "autoencoder_meta.json"), "w") as f:
            json.dump(meta, f, indent=2, default=str)

    @classmethod
    def load(cls, path: str) -> "AutoencoderDetector":
        with open(os.path.join(path, "autoencoder_meta.json"), "r") as f:
            meta = json.load(f)

        hp = meta["hyperparameters"]
        model = cls(
            config=meta["config"],
            random_state=meta["random_state"],
            hidden_dims=hp["hidden_dims"],
            latent_dim=hp["latent_dim"],
            epochs=hp["epochs"],
            batch_size=hp["batch_size"],
            learning_rate=hp["learning_rate"],
            weight_decay=hp["weight_decay"],
            activation=hp["activation"],
            dropout=hp["dropout"],
            early_stopping_patience=hp["early_stopping_patience"],
            validation_split=hp["validation_split"],
        )

        model.name = meta["name"]
        model.feature_names = meta["feature_names"]
        model._training_stats = meta["training_stats"]
        model._score_stats = meta["score_stats"]
        model._training_history = meta["training_history"]
        model.is_fitted = True

        # Load model weights
        input_dim = len(model.feature_names)
        model.model_ = AutoencoderNet(
            input_dim=input_dim,
            hidden_dims=model.hidden_dims,
            latent_dim=model.latent_dim,
            activation=model.activation,
            dropout=model.dropout,
        ).to(model.device)

        model.model_.load_state_dict(torch.load(
            os.path.join(path, "autoencoder_model.pt"),
            map_location=model.device,
        ))
        model.scaler_ = joblib.load(os.path.join(path, "autoencoder_scaler.joblib"))

        return model


# Register the model
ModelRegistry.register("autoencoder", AutoencoderDetector)