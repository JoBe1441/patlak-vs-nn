"""Neural network architectures and training for Ki regression from TACs."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .dataset import Standardizer


class MLP(nn.Module):
    """Fully connected network on the 26 frame values."""

    def __init__(self, n_in: int = 26) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class CNN1D(nn.Module):
    """1-D convolutional network along the time axis of the TAC."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, 3, padding=1), nn.ReLU(),
            nn.Conv1d(16, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(4),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x.unsqueeze(1))).squeeze(-1)


class KiRegressor:
    """Network plus the input/target scaling fitted on its training data."""

    def __init__(self, model: nn.Module, x_scaler: Standardizer, y_scaler: Standardizer):
        self.model = model
        self.x_scaler = x_scaler
        self.y_scaler = y_scaler

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict Ki [1/min] from raw (unscaled) frame values."""
        self.model.eval()
        with torch.no_grad():
            z = self.model(_tensor(self.x_scaler.transform(X))).numpy()
        return self.y_scaler.inverse(z)

    def save(self, path: str | Path, history: dict[str, list[float]]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        scaling = {
            f"{name}_{stat}": torch.as_tensor(np.asarray(getattr(scaler, stat)))
            for name, scaler in (("x", self.x_scaler), ("y", self.y_scaler))
            for stat in ("mean", "sd")
        }
        torch.save(
            dict(
                model_class=type(self.model).__name__,
                state=self.model.state_dict(),
                scaling=scaling,
                history=history,
            ),
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> tuple["KiRegressor", dict[str, list[float]]]:
        c = torch.load(path, weights_only=True)
        model = {"MLP": MLP, "CNN1D": CNN1D}[c["model_class"]]()
        model.load_state_dict(c["state"])
        sc = {k: v.numpy() for k, v in c["scaling"].items()}
        reg = cls(
            model,
            Standardizer(sc["x_mean"], sc["x_sd"]),
            Standardizer(sc["y_mean"], sc["y_sd"]),
        )
        return reg, c["history"]


def _tensor(a: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(np.asarray(a), dtype=torch.float32)


def train_model(
    model_class: type[nn.Module],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 50,
    batch_size: int = 256,
    lr: float = 1e-3,
    patience: int = 10,
    seed: int = 0,
) -> tuple[KiRegressor, dict[str, list[float]]]:
    """Train with Adam and MSE on standardized Ki; keep the best validation epoch.

    Scaling statistics come from the training data only. Training stops after
    ``patience`` epochs without improvement of the validation loss.
    """
    torch.manual_seed(seed)
    model = model_class()
    x_scaler, y_scaler = Standardizer.fit(X_train), Standardizer.fit(y_train)
    xt, yt = _tensor(x_scaler.transform(X_train)), _tensor(y_scaler.transform(y_train))
    xv, yv = _tensor(x_scaler.transform(X_val)), _tensor(y_scaler.transform(y_val))

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    history: dict[str, list[float]] = {"train": [], "val": []}
    best_val, best_state, wait = float("inf"), None, 0

    for _ in range(epochs):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(xt)).split(batch_size):
            optimizer.zero_grad()
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(xv), yv).item()
        history["train"].append(total / len(xt))
        history["val"].append(val)

        if val < best_val:
            best_val, best_state, wait = val, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    return KiRegressor(model, x_scaler, y_scaler), history
