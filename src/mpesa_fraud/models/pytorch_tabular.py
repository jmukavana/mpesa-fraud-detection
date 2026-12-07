"""GPU-accelerated PyTorch tabular neural network and autoencoder anomaly detector."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from mpesa_fraud.utils.hardware import detect_hardware
from mpesa_fraud.utils.io import ensure_dir
from mpesa_fraud.utils.logging import get_logger
from mpesa_fraud.utils.seeding import set_global_seed

logger = get_logger(__name__)


class ResidualBlock(nn.Module):
    """Tabular residual block with BatchNorm, SiLU, and Dropout."""

    def __init__(self, dim: int, dropout: float = 0.25, use_batch_norm: bool = True) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(dim, dim)]
        if use_batch_norm:
            layers.append(nn.BatchNorm1d(dim))
        layers.extend([nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim, dim)])
        if use_batch_norm:
            layers.append(nn.BatchNorm1d(dim))
        self.net = nn.Sequential(*layers)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class TabularFraudNet(nn.Module):
    """Deep tabular neural network with projection, residual blocks, and fraud logit head."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.25,
        use_batch_norm: bool = True,
    ) -> None:
        super().__init__()
        dims = hidden_dims or [256, 128, 64]
        layers: list[nn.Module] = []
        in_d = input_dim
        for h_d in dims:
            layers.append(nn.Linear(in_d, h_d))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(h_d))
            layers.append(nn.SiLU())
            layers.append(nn.Dropout(dropout))
            layers.append(ResidualBlock(h_d, dropout=dropout, use_batch_norm=use_batch_norm))
            in_d = h_d
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(in_d, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x)).squeeze(-1)


class PyTorchTabularClassifier:
    """CUDA-accelerated PyTorch fraud classifier with AMP, early stopping, and checkpointing."""

    def __init__(
        self,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.25,
        use_batch_norm: bool = True,
        batch_size: int = 1024,
        eval_batch_size: int = 4096,
        epochs: int = 30,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        early_stopping_patience: int = 5,
        use_amp: bool = True,
        grad_clip_norm: float = 1.0,
        requested_device: Literal["auto", "cuda", "cpu"] = "auto",
        min_free_vram_mb: int = 1024,
        checkpoint_dir: Path | None = None,
        seed: int = 42,
    ) -> None:
        self.name = "pytorch_mlp"
        self.hidden_dims = hidden_dims or [256, 128, 64]
        self.dropout = dropout
        self.use_batch_norm = use_batch_norm
        self.batch_size = batch_size
        self.eval_batch_size = eval_batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.early_stopping_patience = early_stopping_patience
        self.use_amp = use_amp
        self.grad_clip_norm = grad_clip_norm
        self.requested_device = requested_device
        self.min_free_vram_mb = min_free_vram_mb
        self.checkpoint_dir = checkpoint_dir
        self.seed = seed

        self.input_dim: int = 0
        self.model: TabularFraudNet | None = None
        self.device_used: str = "cpu"
        self.amp_dtype_name: str = "float32"
        self.history: list[dict[str, float]] = []
        self.best_val_pr_auc: float = 0.0
        self.gpu_telemetry: dict[str, Any] = {}

        self.hyperparameters: dict[str, Any] = {
            "hidden_dims": self.hidden_dims,
            "dropout": self.dropout,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "early_stopping_patience": self.early_stopping_patience,
            "use_amp": self.use_amp,
        }

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> PyTorchTabularClassifier:
        set_global_seed(self.seed)
        hw = detect_hardware(
            requested_device=self.requested_device,
            min_free_vram_mb=self.min_free_vram_mb,
            requested_amp=self.use_amp,
        )
        self.device_used = hw.selected_device
        device = torch.device(self.device_used)
        amp_cfg = hw.amp_config
        self.amp_dtype_name = amp_cfg.dtype_name

        if hw.gpus:
            g0 = hw.gpus[0]
            self.gpu_telemetry = {
                "gpu_name": g0.name,
                "cuda_version": hw.torch_cuda_version,
                "free_vram_mb": g0.free_memory_mb,
                "total_vram_mb": g0.total_memory_mb,
                "utilization_percent": g0.utilization_percent,
                "training_device": self.device_used,
                "amp_dtype": amp_cfg.dtype_name,
            }
        else:
            self.gpu_telemetry = {
                "gpu_name": "None",
                "cuda_version": None,
                "free_vram_mb": 0,
                "training_device": "cpu",
                "amp_dtype": "float32",
            }

        logger.info("pytorch_training_started", **self.gpu_telemetry)

        self.input_dim = int(x_train.shape[1])
        self.model = TabularFraudNet(
            input_dim=self.input_dim,
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
            use_batch_norm=self.use_batch_norm,
        ).to(device)

        pos_count = max(1.0, float(np.sum(y_train == 1)))
        neg_count = max(1.0, float(np.sum(y_train == 0)))
        pos_weight = torch.tensor([min(neg_count / pos_count, 50.0)], dtype=torch.float32, device=device)

        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, self.epochs))

        amp_dtype = torch.float16 if amp_cfg.dtype_name == "float16" else (
            torch.bfloat16 if amp_cfg.dtype_name == "bfloat16" else torch.float32
        )
        scaler = torch.amp.GradScaler("cuda", enabled=amp_cfg.use_grad_scaler)

        train_ds = TensorDataset(
            torch.from_numpy(np.ascontiguousarray(x_train, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.float32)),
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=min(self.batch_size, max(16, len(train_ds))),
            shuffle=True,
            drop_last=len(train_ds) > self.batch_size,
            pin_memory=(self.device_used == "cuda"),
        )

        best_state: dict[str, torch.Tensor] | None = None
        best_score = -1.0
        patience_counter = 0

        ckpt_path: Path | None = None
        if self.checkpoint_dir is not None:
            ensure_dir(self.checkpoint_dir)
            ckpt_path = self.checkpoint_dir / "pytorch_mlp_best.pt"

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            running_loss = 0.0
            n_batches = 0

            for xb, yb in train_loader:
                xb = xb.to(device, non_blocking=(self.device_used == "cuda"))
                yb = yb.to(device, non_blocking=(self.device_used == "cuda"))
                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast(
                    device_type=self.device_used,
                    dtype=amp_dtype,
                    enabled=amp_cfg.enabled,
                ):
                    logits = self.model(xb)
                    loss = criterion(logits, yb)

                if amp_cfg.use_grad_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                    optimizer.step()

                running_loss += float(loss.item())
                n_batches += 1

            scheduler.step()
            avg_loss = running_loss / max(1, n_batches)

            val_pr_auc = 0.0
            if x_val is not None and y_val is not None and len(np.unique(y_val)) > 1:
                val_probs = self.predict_fraud_proba(x_val)
                val_pr_auc = float(average_precision_score(y_val, val_probs))
            else:
                val_pr_auc = -avg_loss

            self.history.append(
                {
                    "epoch": float(epoch),
                    "train_loss": round(avg_loss, 6),
                    "val_pr_auc": round(val_pr_auc, 6),
                }
            )

            if val_pr_auc > best_score:
                best_score = val_pr_auc
                patience_counter = 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                if ckpt_path is not None:
                    torch.save(best_state, ckpt_path)
            else:
                patience_counter += 1
                if patience_counter >= self.early_stopping_patience:
                    logger.info("pytorch_early_stopping", epoch=epoch, best_val_pr_auc=round(best_score, 5))
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.best_val_pr_auc = max(0.0, best_score)
        self.model.eval()
        logger.info(
            "pytorch_training_completed",
            epochs_ran=len(self.history),
            best_val_pr_auc=round(self.best_val_pr_auc, 5),
            device=self.device_used,
        )
        return self

    def predict_fraud_proba(self, x: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("PyTorchTabularClassifier must be fitted before prediction.")
        device = torch.device(self.device_used if (self.device_used == "cuda" and torch.cuda.is_available()) else "cpu")
        self.model.to(device)
        self.model.eval()

        ds = TensorDataset(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)))
        loader = DataLoader(ds, batch_size=self.eval_batch_size, shuffle=False)
        outputs: list[np.ndarray] = []
        with torch.no_grad():
            for (xb,) in loader:
                xb = xb.to(device)
                logits = self.model(xb)
                probs = torch.sigmoid(logits).detach().cpu().numpy()
                outputs.append(probs)
        return np.concatenate(outputs, axis=0).astype(np.float64)

    def get_feature_importance(self, feature_names: list[str]) -> dict[str, float]:
        if self.model is None:
            return {}
        first_linear = self.model.backbone[0]
        if not isinstance(first_linear, nn.Linear):
            return {}
        weights = first_linear.weight.detach().abs().mean(dim=0).cpu().numpy()
        if len(weights) != len(feature_names):
            return {}
        total = float(weights.sum())
        if total > 0:
            weights = weights / total
        ranked = sorted(zip(feature_names, weights.tolist(), strict=True), key=lambda kv: kv[1], reverse=True)
        return {k: round(float(v), 6) for k, v in ranked[:25]}

    def save(self, path: Path) -> Path:
        if self.model is None:
            raise RuntimeError("Cannot save an unfitted PyTorchTabularClassifier.")
        ensure_dir(path.parent)
        payload = {
            "input_dim": self.input_dim,
            "hidden_dims": self.hidden_dims,
            "dropout": self.dropout,
            "use_batch_norm": self.use_batch_norm,
            "device_used": self.device_used,
            "amp_dtype_name": self.amp_dtype_name,
            "hyperparameters": self.hyperparameters,
            "history": self.history,
            "best_val_pr_auc": self.best_val_pr_auc,
            "gpu_telemetry": self.gpu_telemetry,
            "state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
        }
        torch.save(payload, path)
        return path

    @classmethod
    def load(
        cls,
        path: Path,
        device: Literal["auto", "cuda", "cpu"] = "auto",
    ) -> PyTorchTabularClassifier:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(
            hidden_dims=payload["hidden_dims"],
            dropout=payload["dropout"],
            use_batch_norm=payload["use_batch_norm"],
            requested_device=device,
        )
        obj.input_dim = int(payload["input_dim"])
        obj.hyperparameters = payload.get("hyperparameters", {})
        obj.history = payload.get("history", [])
        obj.best_val_pr_auc = float(payload.get("best_val_pr_auc", 0.0))
        obj.gpu_telemetry = payload.get("gpu_telemetry", {})
        hw = detect_hardware(requested_device=device)
        obj.device_used = hw.selected_device
        obj.model = TabularFraudNet(
            input_dim=obj.input_dim,
            hidden_dims=obj.hidden_dims,
            dropout=obj.dropout,
            use_batch_norm=obj.use_batch_norm,
        )
        obj.model.load_state_dict(payload["state_dict"])
        obj.model.to(torch.device(obj.device_used))
        obj.model.eval()
        return obj
