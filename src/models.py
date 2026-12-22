"""Compact convolutional and LCNN-LSTM detectors and checkpoint loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn

MODEL_MODES: dict[str, str] = {
    "model_a": "clean",
    "model_b": "augmented",
    "model_c": "rawboost",
}


class ForensicAudioCNN(nn.Module):
    """Classify a single-channel feature map with one spoof logit per example."""

    def __init__(self, channels: Sequence[int] = (16, 32, 64, 96), dropout: float = 0.25) -> None:
        super().__init__()
        if len(channels) != 4 or any(width < 1 for width in channels):
            raise ValueError("The CNN requires four positive channel widths.")
        blocks = []
        in_channels = 1
        for width in channels:
            blocks.append(nn.Sequential(
                nn.Conv2d(in_channels, width, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ))
            in_channels = width
        self.encoder = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_channels, 1))

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> ForensicAudioCNN:
        """Build the architecture shared across all training modes."""
        return cls(**config["model"])

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return raw logits in batch order."""
        pooled = self.encoder(features).mean(dim=(-2, -1))
        return self.classifier(pooled).squeeze(-1)


class _MFM(nn.Module):
    """Max-Feature-Map activation taking the elementwise max over two channel halves."""

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        first, second = features.chunk(2, dim=1)
        return torch.maximum(first, second)


class LCNNLSTM(nn.Module):
    """LFCC-LCNN-LSTM-sum detector producing one raw spoof logit per example."""

    def __init__(self, dropout: float = 0.7, n_bins: int = 60) -> None:
        super().__init__()
        if n_bins < 16:
            raise ValueError("LCNNLSTM requires at least 16 frequency bins after four 2x2 pools.")
        self.n_bins = n_bins
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=5, padding=2),
            _MFM(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=1, padding=0),
            _MFM(),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 96, kernel_size=3, padding=1),
            _MFM(),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(48),
            nn.Conv2d(48, 96, kernel_size=1, padding=0),
            _MFM(),
            nn.BatchNorm2d(48),
            nn.Conv2d(48, 128, kernel_size=3, padding=1),
            _MFM(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=1, padding=0),
            _MFM(),
            nn.BatchNorm2d(64),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            _MFM(),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 64, kernel_size=1, padding=0),
            _MFM(),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            _MFM(),
            nn.MaxPool2d(2),
            nn.Dropout(dropout),
        )
        feature_dim = 32 * (n_bins // 16)
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=feature_dim // 2,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
        )
        self.classifier = nn.Linear(feature_dim, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return raw logits in batch order for inputs of shape (batch, 1, bins, frames)."""
        if features.ndim != 4 or features.shape[1] != 1:
            raise ValueError(f"Expected input of shape (batch, 1, bins, frames), got {tuple(features.shape)}.")
        if features.shape[2] != self.n_bins:
            raise ValueError(f"Expected {self.n_bins} frequency bins, got {features.shape[2]}.")
        if features.shape[3] < 16:
            raise ValueError(f"Expected at least 16 time frames, got {features.shape[3]}.")
        encoded = self.encoder(features)
        sequence = encoded.permute(0, 3, 1, 2).reshape(encoded.size(0), encoded.size(3), -1)
        recurrent, _ = self.lstm(sequence)
        pooled = (recurrent + sequence).mean(dim=1)
        return self.classifier(pooled).squeeze(-1)


def build_model(config: Mapping[str, Any]) -> nn.Module:
    """Construct the configured detector architecture."""
    model_cfg = dict(config["model"])
    architecture = model_cfg.pop("architecture", "cnn")
    if architecture == "cnn":
        return ForensicAudioCNN(**model_cfg)
    if architecture == "lcnn_lstm":
        dropout = model_cfg.pop("dropout", 0.7)
        if "n_bins" in model_cfg:
            n_bins = model_cfg.pop("n_bins")
        elif "features" in config:
            features = config["features"]
            base_bins = features["n_mels"] if features["type"] == "log_mel" else features["n_lfcc"]
            n_bins = base_bins * 3 if features.get("deltas", False) else base_bins
        else:
            n_bins = 60
        if model_cfg:
            raise ValueError(f"Unsupported model settings for lcnn_lstm: {sorted(model_cfg)}.")
        return LCNNLSTM(dropout=dropout, n_bins=n_bins)
    raise ValueError(f"Unknown model architecture {architecture!r}.")


def resolve_device(name: str = "auto") -> torch.device:
    """Select CUDA when available or honor an explicit device."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable in this PyTorch environment.")
    return device


def load_cnn_checkpoint(
    path: str | Path, device: torch.device | str = "cpu"
) -> tuple[nn.Module, dict[str, Any]]:
    """Restore the model and its training metadata from a Phase 2 checkpoint."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1:
        raise ValueError(f"Unsupported CNN checkpoint format in {path}.")
    model = build_model(checkpoint["config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), checkpoint
