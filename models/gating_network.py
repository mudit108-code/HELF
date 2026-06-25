"""
models/gating_network.py
Adaptive Gating MLP — context-conditioned fusion weight generator.

Takes raw input context features (NOT base model outputs) and produces
softmax-normalized weights for each component model (TCN, LGBM).
This is the key innovation: weights adapt sample-by-sample based on
demand regime signals, not fixed at training time.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from typing import Optional, List, Tuple
import joblib


class GatingMLP(nn.Module):
    """
    Lightweight MLP producing softmax fusion weights over n_models.

    Architecture: [n_context] → 64 → 32 → n_models (softmax)
    """

    def __init__(self, n_context: int, n_models: int = 2, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_context, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, n_models),
        )
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.net(x)
        return self.softmax(logits)


class AdaptiveGatingNetwork:
    """
    Sklearn-style wrapper for the GatingMLP.

    Training objective: minimise MSE of the weighted ensemble prediction
    against ground truth, with the base model predictions fixed.

    Inputs to the gating network:
        - Raw context features (volatility, seasonality, momentum)
        - NOT base model outputs — this is what makes it a gating mechanism,
          not a stacked meta-learner.
    """

    def __init__(
        self,
        n_models: int = 2,
        dropout: float = 0.3,
        lr: float = 1e-3,
        epochs: int = 100,
        batch_size: int = 256,
        patience: int = 15,
        device: Optional[str] = None,
    ):
        self.n_models = n_models
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[GatingMLP] = None
        self.scaler = StandardScaler()
        self.context_cols: list = []
        self.is_fitted = False
        self.train_losses: list = []
        self.val_losses: list = []

    def fit(
        self,
        X_context: pd.DataFrame,
        base_preds: np.ndarray,   # shape (N, n_models)
        y_true: pd.Series,
        X_val_context: Optional[pd.DataFrame] = None,
        base_preds_val: Optional[np.ndarray] = None,
        y_val: Optional[pd.Series] = None,
        context_cols: Optional[list] = None,
    ) -> "AdaptiveGatingNetwork":
        self.context_cols = context_cols or list(X_context.columns)

        Xc = self.scaler.fit_transform(X_context[self.context_cols].values).astype(np.float32)
        bp = base_preds.astype(np.float32)
        yt = y_true.values.astype(np.float32)

        n_context = Xc.shape[1]
        self.model = GatingMLP(n_context, self.n_models, self.dropout).to(self.device)
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        criterion = nn.MSELoss()
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

        train_ds = TensorDataset(
            torch.tensor(Xc).to(self.device),
            torch.tensor(bp).to(self.device),
            torch.tensor(yt).to(self.device),
        )
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)

        best_val = float("inf")
        patience_cnt = 0
        best_state = None

        val_loader = None
        if X_val_context is not None and base_preds_val is not None and y_val is not None:
            Xvc = self.scaler.transform(X_val_context[self.context_cols].values).astype(np.float32)
            bpv = base_preds_val.astype(np.float32)
            yv = y_val.values.astype(np.float32)
            val_ds = TensorDataset(
                torch.tensor(Xvc).to(self.device),
                torch.tensor(bpv).to(self.device),
                torch.tensor(yv).to(self.device),
            )
            val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False)

        for epoch in range(self.epochs):
            self.model.train()
            epoch_loss = 0.0
            for xb, pb, yb in train_loader:
                optimizer.zero_grad()
                weights = self.model(xb)              # (B, n_models)
                ensemble_pred = (weights * pb).sum(dim=1)
                loss = criterion(ensemble_pred, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += loss.item()
            avg_train = epoch_loss / len(train_loader)
            self.train_losses.append(avg_train)

            if val_loader is not None:
                self.model.eval()
                val_loss = 0.0
                with torch.no_grad():
                    for xb, pb, yb in val_loader:
                        weights = self.model(xb)
                        ep = (weights * pb).sum(dim=1)
                        val_loss += criterion(ep, yb).item()
                avg_val = val_loss / len(val_loader)
                self.val_losses.append(avg_val)
                scheduler.step(avg_val)

                if avg_val < best_val:
                    best_val = avg_val
                    best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                    patience_cnt = 0
                else:
                    patience_cnt += 1
                    if patience_cnt >= self.patience:
                        if best_state:
                            self.model.load_state_dict(best_state)
                        break
            else:
                scheduler.step(avg_train)

        self.is_fitted = True
        return self

    def predict_weights(self, X_context: pd.DataFrame) -> np.ndarray:
        """Returns fusion weights shape (N, n_models)."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted.")
        self.model.eval()
        Xc = self.scaler.transform(X_context[self.context_cols].values).astype(np.float32)
        tensor = torch.tensor(Xc).to(self.device)
        with torch.no_grad():
            weights = self.model(tensor).cpu().numpy()
        return weights

    def predict(self, X_context: pd.DataFrame, base_preds: np.ndarray) -> np.ndarray:
        """Returns weighted ensemble predictions."""
        weights = self.predict_weights(X_context)
        return (weights * base_preds).sum(axis=1)

    def save(self, path: str) -> None:
        torch.save({
            "model_state": self.model.state_dict(),
            "scaler": self.scaler,
            "context_cols": self.context_cols,
            "n_models": self.n_models,
            "dropout": self.dropout,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
        }, path)

    @classmethod
    def load(cls, path: str) -> "AdaptiveGatingNetwork":
        data = torch.load(path, map_location="cpu")
        obj = cls(n_models=data["n_models"], dropout=data["dropout"])
        obj.scaler = data["scaler"]
        obj.context_cols = data["context_cols"]
        n_context = len(obj.context_cols)
        obj.model = GatingMLP(n_context, data["n_models"], data["dropout"])
        obj.model.load_state_dict(data["model_state"])
        obj.train_losses = data.get("train_losses", [])
        obj.val_losses = data.get("val_losses", [])
        obj.is_fitted = True
        return obj
