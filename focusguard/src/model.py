"""1D-CNN attento vs affaticato on windows of per-frame features, plus the predictor used by evaluate.py and live.

Input: (batch, T steps, C channels) z-scored windows from src/dataset.py. Output: 2 logits (0 attento, 1 affaticato).
Distratto is not a model class: the rules decide it.

Self-test:  python -m src.model   (random input, prints parameters and output shape; no data needed)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from src.config import resolve_path
from src.dataset import Normalizer

MODEL_CLASSES = {0: "attento", 1: "affaticato"}


class FatigueCNN(nn.Module):
    """Conv1d blocks (Conv1d + BatchNorm + ReLU) -> global average pooling over time -> dropout -> Linear."""

    def __init__(self, n_channels: int, hidden: list[int] | tuple[int, ...] = (32, 64, 64),
                 kernel_size: int = 5, dropout: float = 0.3, n_classes: int = 2):
        super().__init__()
        layers: list[nn.Module] = []
        prev = n_channels
        for width in hidden:
            layers += [nn.Conv1d(prev, width, kernel_size, padding=kernel_size // 2),
                       nn.BatchNorm1d(width), nn.ReLU()]
            prev = width
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(prev, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, T, C) -> logits (batch, n_classes)."""
        h = self.features(x.transpose(1, 2))      # Conv1d wants (batch, C, T)
        return self.head(h.mean(dim=2))


def model_kwargs(cfg: dict[str, Any], n_channels: int) -> dict[str, Any]:
    mc = cfg["model"]
    return {"n_channels": n_channels, "hidden": [int(h) for h in mc["hidden"]],
            "kernel_size": int(mc["kernel_size"]), "dropout": float(mc["dropout"])}


def save_checkpoint(path: str | Path, model: FatigueCNN, kwargs: dict[str, Any], normalizer: Normalizer,
                    extra: dict[str, Any]) -> Path:
    """Weights + architecture + channels + z-score stats in one file (plain types only, loads with weights_only)."""
    p = resolve_path(str(path))
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "model_kwargs": kwargs, "channels": normalizer.channels,
                "normalizer": normalizer.to_dict(), "classes": MODEL_CLASSES, **extra}, p)
    return p


class FatiguePredictor:
    """Loads models/fatigue_cnn.pt and turns raw windows (with NaN) into P(affaticato)."""

    def __init__(self, path: str | Path, device: str = "cpu"):
        ckpt = torch.load(resolve_path(str(path)), map_location=device, weights_only=True)
        self.device = device
        self.channels: list[str] = list(ckpt["channels"])
        self.normalizer = Normalizer.from_dict(ckpt["normalizer"])
        self.model = FatigueCNN(**ckpt["model_kwargs"]).to(device).eval()
        self.model.load_state_dict(ckpt["state_dict"])
        self.info = {k: v for k, v in ckpt.items() if k not in ("state_dict", "normalizer")}

    @torch.no_grad()
    def predict_proba(self, X_raw: np.ndarray, channels: list[str] | None = None, batch: int = 1024) -> np.ndarray:
        """X_raw: (N, T, C) windows from src/dataset.py, same channel order. Returns P(affaticato), shape (N,)."""
        Z = self.normalizer.transform(X_raw, channels)
        out = []
        for i in range(0, len(Z), batch):
            logits = self.model(torch.from_numpy(Z[i:i + batch]).to(self.device))
            out.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0, np.float32)


if __name__ == "__main__":
    from src.config import load_config

    cfg = load_config()
    dc = cfg["dataset"]
    T, C = int(round(dc["window_s"] * dc["fps"])), len(dc["channels"])
    net = FatigueCNN(**model_kwargs(cfg, C))
    x = torch.randn(8, T, C)
    print(f"input {tuple(x.shape)} -> logits {tuple(net(x).shape)}; "
          f"parameters={sum(p.numel() for p in net.parameters()):,}")
