"""Compact convolutional detector and checkpoint loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn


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
        """Build the architecture used for both training modes."""
        return cls(**config["model"])

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return raw logits in batch order."""
        pooled = self.encoder(features).mean(dim=(-2, -1))
        return self.classifier(pooled).squeeze(-1)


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
) -> tuple[ForensicAudioCNN, dict[str, Any]]:
    """Restore the model and its training metadata from a Phase 2 checkpoint."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1:
        raise ValueError(f"Unsupported CNN checkpoint format in {path}.")
    model = ForensicAudioCNN.from_config(checkpoint["config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), checkpoint
