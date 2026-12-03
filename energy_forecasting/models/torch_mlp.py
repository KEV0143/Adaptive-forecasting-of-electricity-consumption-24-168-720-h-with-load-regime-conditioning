from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .base import RecursiveFeatureModel
from ..feature_engineering import FeatureSpec
from ..gpu_utils import torch_device_name


class DenseRegressor(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: tuple[int, ...], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(current_dim, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            current_dim = hidden_dim
        layers.append(nn.Linear(current_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs).squeeze(-1)


class TorchMLPModel(RecursiveFeatureModel):
    def __init__(self, feature_spec: FeatureSpec, params: dict[str, object], random_seed: int = 42) -> None:
        super().__init__(name="TorchMLP", feature_spec=feature_spec)
        self.params = dict(params)
        self.random_seed = random_seed
        self.scaler = StandardScaler()
        self.device = torch.device(torch_device_name())
        self.use_amp = self.device.type == "cuda"
        self.model: DenseRegressor | None = None

    def _fit_estimator(self, X: pd.DataFrame, y: pd.Series) -> None:
        torch.manual_seed(self.random_seed)
        np.random.seed(self.random_seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.random_seed)
            torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

        X_np = X.to_numpy(dtype=np.float32)
        y_np = y.to_numpy(dtype=np.float32)
        split_idx = int(len(X_np) * 0.9)
        X_train, X_valid = X_np[:split_idx], X_np[split_idx:]
        y_train, y_valid = y_np[:split_idx], y_np[split_idx:]

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_valid_scaled = self.scaler.transform(X_valid)

        train_dataset = TensorDataset(
            torch.tensor(X_train_scaled, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.float32),
        )
        valid_dataset = TensorDataset(
            torch.tensor(X_valid_scaled, dtype=torch.float32),
            torch.tensor(y_valid, dtype=torch.float32),
        )

        batch_size = int(self.params["batch_size"])
        pin_memory = self.device.type == "cuda"
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=pin_memory,
        )
        valid_loader = DataLoader(
            valid_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=pin_memory,
        )

        self.model = DenseRegressor(
            input_dim=X_train_scaled.shape[1],
            hidden_dims=tuple(int(v) for v in self.params["hidden_dims"]),
            dropout=float(self.params["dropout"]),
        ).to(self.device)

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(self.params["learning_rate"]),
            weight_decay=float(self.params["weight_decay"]),
        )
        criterion = nn.SmoothL1Loss()
        scaler = torch.amp.GradScaler(device="cuda", enabled=self.use_amp)
        best_state: dict[str, torch.Tensor] | None = None
        best_loss = float("inf")
        patience = int(self.params["patience"])
        remaining_patience = patience

        for _ in range(int(self.params["max_epochs"])):
            self.model.train()
            for batch_inputs, batch_targets in train_loader:
                batch_inputs = batch_inputs.to(self.device, non_blocking=pin_memory)
                batch_targets = batch_targets.to(self.device, non_blocking=pin_memory)
                optimizer.zero_grad()
                with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
                    outputs = self.model(batch_inputs)
                    loss = criterion(outputs, batch_targets)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            self.model.eval()
            losses: list[float] = []
            with torch.no_grad():
                for batch_inputs, batch_targets in valid_loader:
                    batch_inputs = batch_inputs.to(self.device, non_blocking=pin_memory)
                    batch_targets = batch_targets.to(self.device, non_blocking=pin_memory)
                    with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
                        outputs = self.model(batch_inputs)
                        losses.append(float(criterion(outputs, batch_targets).item()))

            valid_loss = float(np.mean(losses)) if losses else float("inf")
            if valid_loss < best_loss:
                best_loss = valid_loss
                best_state = copy.deepcopy(self.model.state_dict())
                remaining_patience = patience
            else:
                remaining_patience -= 1
                if remaining_patience <= 0:
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)

    def _predict_estimator(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model must be fitted before prediction.")
        X_scaled = self.scaler.transform(X.to_numpy(dtype=np.float32))
        inputs = torch.tensor(X_scaled, dtype=torch.float32, device=self.device)
        self.model.eval()
        with torch.no_grad():
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
                outputs = self.model(inputs).detach().cpu().numpy()
        return outputs.reshape(-1)
