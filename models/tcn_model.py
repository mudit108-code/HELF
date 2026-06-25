"""
models/tcn_model.py
Temporal Convolutional Network (TCN) for sequential demand forecasting.
Uses dilated causal convolutions with residual connections.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from typing import Optional, Tuple
import joblib


# ─── TCN Building Blocks ───────────────────────────────────────────────────────

class CausalConv1d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel, dilation):
        super().__init__()
        self.padding = (kernel - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel, padding=self.padding, dilation=dilation)

    def forward(self, x):
        out = self.conv(x)
        return out[:, :, :-self.padding] if self.padding else out


class TCNResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel, dilation, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            CausalConv1d(in_ch, out_ch, kernel, dilation),
            nn.BatchNorm1d(out_ch), nn.ReLU(), nn.Dropout(dropout),
            CausalConv1d(out_ch, out_ch, kernel, dilation),
            nn.BatchNorm1d(out_ch), nn.ReLU(), nn.Dropout(dropout),
        )
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.net(x) + self.skip(x))


class TCNNetwork(nn.Module):
    def __init__(self, n_features, n_channels=32, n_levels=4, kernel_size=3, dropout=0.2):
        super().__init__()
        layers = []
        in_ch = n_features
        for i in range(n_levels):
            layers.append(TCNResidualBlock(in_ch, n_channels, kernel_size, 2**i, dropout))
            in_ch = n_channels
        self.network = nn.Sequential(*layers)
        self.head = nn.Linear(n_channels, 1)

    def forward(self, x):
        out = self.network(x)
        return self.head(out[:, :, -1]).squeeze(-1)


# ─── Sklearn-compatible wrapper ────────────────────────────────────────────────

class TCNForecaster:
    def __init__(self, seq_len=28, n_channels=32, n_levels=4, kernel_size=3,
                 dropout=0.2, lr=1e-3, epochs=50, batch_size=128, patience=10, device=None):
        self.seq_len = seq_len
        self.n_channels = n_channels
        self.n_levels = n_levels
        self.kernel_size = kernel_size
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.x_scaler = StandardScaler()
        self.y_scaler = StandardScaler()
        self.feature_cols = []
        self.is_fitted = False
        self.train_losses = []
        self.val_losses = []

    def _make_sequences(self, X, y):
        Xs, ys = [], []
        for i in range(self.seq_len, len(X)):
            Xs.append(X[i - self.seq_len: i].T)
            ys.append(y[i])
        return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.float32)

    def fit(self, X_train, y_train, X_val=None, y_val=None, feature_cols=None):
        self.feature_cols = feature_cols or list(X_train.columns)

        Xt = self.x_scaler.fit_transform(X_train[self.feature_cols].values)
        yt_raw = y_train.values.reshape(-1, 1)
        yt = self.y_scaler.fit_transform(yt_raw).ravel().astype(np.float32)

        Xs_train, ys_train = self._make_sequences(Xt, yt)

        self.model = TCNNetwork(
            n_features=len(self.feature_cols),
            n_channels=self.n_channels,
            n_levels=self.n_levels,
            kernel_size=self.kernel_size,
            dropout=self.dropout,
        ).to(self.device)

        optimizer = optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        criterion = nn.MSELoss()
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

        train_ds = TensorDataset(
            torch.tensor(Xs_train).to(self.device),
            torch.tensor(ys_train).to(self.device),
        )
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)

        val_loader = None
        if X_val is not None and y_val is not None:
            Xv = self.x_scaler.transform(X_val[self.feature_cols].values)
            yv = self.y_scaler.transform(y_val.values.reshape(-1, 1)).ravel().astype(np.float32)
            Xt_tail = Xt[-self.seq_len:]
            Xv_full = np.vstack([Xt_tail, Xv])
            yt_tail = yt[-self.seq_len:]
            yv_full = np.concatenate([yt_tail, yv])
            Xs_val, ys_val = self._make_sequences(Xv_full, yv_full)
            val_ds = TensorDataset(
                torch.tensor(Xs_val).to(self.device),
                torch.tensor(ys_val).to(self.device),
            )
            val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False)

        best_val_loss = float("inf")
        patience_cnt = 0
        best_state = None

        for epoch in range(self.epochs):
            self.model.train()
            epoch_loss = 0.0
            for xb, yb in train_loader:
                optimizer.zero_grad()
                pred = self.model(xb)
                loss = criterion(pred, yb)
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
                    for xb, yb in val_loader:
                        pred = self.model(xb)
                        val_loss += criterion(pred, yb).item()
                avg_val = val_loss / len(val_loader)
                self.val_losses.append(avg_val)
                scheduler.step(avg_val)
                if avg_val < best_val_loss:
                    best_val_loss = avg_val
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

    def predict(self, X):
        if not self.is_fitted:
            raise RuntimeError("Model not fitted.")
        self.model.eval()
        Xs = self.x_scaler.transform(X[self.feature_cols].values)
        # Use zeros as dummy y for sequence building
        ys = np.zeros(len(Xs), dtype=np.float32)
        Xseq, _ = self._make_sequences(Xs, ys)
        if len(Xseq) == 0:
            return np.zeros(len(X))
        tensor = torch.tensor(Xseq).to(self.device)
        with torch.no_grad():
            preds_scaled = self.model(tensor).cpu().numpy()
        # Inverse transform
        preds = self.y_scaler.inverse_transform(preds_scaled.reshape(-1, 1)).ravel()
        # Pad leading predictions
        pad = np.full(self.seq_len, preds[0] if len(preds) > 0 else 0.0)
        out = np.concatenate([pad, preds])
        return np.maximum(out[:len(X)], 0)

    def save(self, path):
        torch.save({
            "model_state": self.model.state_dict(),
            "x_scaler": self.x_scaler,
            "y_scaler": self.y_scaler,
            "feature_cols": self.feature_cols,
            "config": {
                "seq_len": self.seq_len, "n_channels": self.n_channels,
                "n_levels": self.n_levels, "kernel_size": self.kernel_size,
                "dropout": self.dropout,
            },
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
        }, path)

    @classmethod
    def load(cls, path):
        data = torch.load(path, map_location="cpu")
        cfg = data["config"]
        obj = cls(**cfg)
        obj.x_scaler = data["x_scaler"]
        obj.y_scaler = data["y_scaler"]
        obj.feature_cols = data["feature_cols"]
        n_features = len(obj.feature_cols)
        obj.model = TCNNetwork(n_features=n_features, **cfg)
        obj.model.load_state_dict(data["model_state"])
        obj.train_losses = data.get("train_losses", [])
        obj.val_losses = data.get("val_losses", [])
        obj.is_fitted = True
        return obj
