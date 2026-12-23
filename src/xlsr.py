"""Spoof detector built from frozen XLS-R 300M features and a small trained head."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .dataset import utterance_rng
from .features import WaveformPreprocessor, load_config
from .forensic_report import file_sha256

LAYERS = (2, 4, 6, 8, 10, 12, 14, 16, 20, 24)


class Head(nn.Module):
    """Linear or small-MLP head over one or all standardized layers."""

    def __init__(self, mean: torch.Tensor, scale: torch.Tensor, layers: Any, hidden: int = 0, dropout: float = 0.5) -> None:
        super().__init__()
        self.layers, self.hidden = list(layers), hidden
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)
        n, d = len(self.layers), mean.shape[-1]
        if hidden:
            self.mix = nn.Parameter(torch.zeros(n))
            self.net = nn.Sequential(
                nn.Dropout(dropout), nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
            )
        else:
            self.weight = nn.Parameter(torch.zeros(n, d))
            self.bias = nn.Parameter(torch.zeros(n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map (batch, all stored layers, dimension) to one spoof score per clip."""
        z = (x[:, self.layers].float() - self.mean) / self.scale
        if self.hidden:
            return self.net((z * self.mix.softmax(0)[None, :, None]).sum(1)).squeeze(-1)
        return ((z * self.weight).sum(-1) + self.bias).mean(1)


def load_heads(path: str | Path, device: torch.device | str = "cpu") -> tuple[dict[str, Any], list[Head]]:
    """Restore the selected head ensemble and its metadata."""
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    heads = []
    for saved in artifact["heads"]:
        head = Head(saved["state"]["mean"], saved["state"]["scale"], saved["layers"], saved["hidden"])
        head.load_state_dict(saved["state"])
        heads.append(head.to(device).eval())
    return artifact, heads


def pool_layers(backbone: nn.Module, waveforms: torch.Tensor) -> torch.Tensor:
    """Time-average the chosen hidden layers of level-normalized waveforms."""
    x = waveforms.float()
    x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-7)
    hidden = backbone(x.to(next(backbone.parameters()).dtype), output_hidden_states=True).hidden_states
    return torch.stack([hidden[i].float().mean(1) for i in LAYERS], 1)


class XLSRDetector:
    """Score waveforms exactly as the training features were extracted."""

    def __init__(self, directory: str | Path, device: torch.device) -> None:
        from transformers import Wav2Vec2Model

        directory = Path(directory)
        self.device = device
        self.calibration = json.loads((directory / "calibration.json").read_text(encoding="utf-8"))
        if file_sha256(directory / "head.pt") != self.calibration["model"]["checkpoint_sha256"]:
            raise ValueError("The XLS-R calibration does not match head.pt. Run experiments/xlsr_calibrate.py again.")
        _, self.heads = load_heads(directory / "head.pt", device)
        backbone = Wav2Vec2Model.from_pretrained(directory / "backbone", local_files_only=True).to(device).eval()
        self.backbone = backbone.half() if device.type == "cuda" else backbone
        config = load_config(Path(__file__).resolve().parents[1] / "config_modern.yaml")
        self.preprocess, self.seed = WaveformPreprocessor.from_config(config), config["seed"]

    @torch.inference_mode()
    def score(self, waveform: np.ndarray, condition: str, key: str) -> float:
        """Return the mean head score for one decoded recording."""
        prepared = self.preprocess(waveform, condition=condition, rng=utterance_rng(self.seed, key))
        pooled = pool_layers(self.backbone, torch.from_numpy(prepared)[None].to(self.device))
        return float(np.mean([head(pooled).item() for head in self.heads]))
