"""Stronger CNN detector: linear filterbank, SE-ResNet, and attentive statistics pooling on raw waveforms."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .dataset import utterance_rng
from .features import WaveformPreprocessor, load_config
from .forensic_report import file_sha256


class FilterbankFrontend(nn.Module):
    """Log linear-filterbank energies with the per-clip channel average removed."""

    def __init__(self, bands: int = 80, n_fft: int = 512, win: int = 400, hop: int = 160) -> None:
        super().__init__()
        self.n_fft, self.win, self.hop = n_fft, win, hop
        self.register_buffer("window", torch.hann_window(win), persistent=False)
        edges = torch.linspace(0, n_fft // 2, bands + 2)
        bins = torch.arange(n_fft // 2 + 1)[:, None]
        up = (bins - edges[:-2]) / (edges[1:-1] - edges[:-2])
        down = (edges[2:] - bins) / (edges[2:] - edges[1:-1])
        self.register_buffer("bank", torch.minimum(up, down).clamp_min(0), persistent=False)

    @torch.autocast("cuda", enabled=False)
    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        """Map (batch, samples) to (batch, 1, bands, frames)."""
        wave = wave.float()
        wave = wave / wave.std(1, keepdim=True).clamp_min(1e-5)
        spec = torch.stft(wave, self.n_fft, self.hop, self.win, self.window, return_complex=True).abs().square()
        x = torch.log(torch.einsum("bft,fk->bkt", spec, self.bank) + 1e-4)
        return ((x - x.mean(2, keepdim=True)) / 3.0)[:, None]


class SEBlock(nn.Module):
    """Pre-activation residual block with channel attention."""

    def __init__(self, inputs: int, outputs: int, stride: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.BatchNorm2d(inputs), nn.ReLU(), nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False),
            nn.BatchNorm2d(outputs), nn.ReLU(), nn.Conv2d(outputs, outputs, 3, 1, 1, bias=False),
        )
        self.attention = nn.Sequential(nn.Linear(outputs, outputs // 8), nn.ReLU(), nn.Linear(outputs // 8, outputs), nn.Sigmoid())
        self.skip = nn.Identity() if inputs == outputs and stride == 1 else nn.Conv2d(inputs, outputs, 1, stride, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.body(x)
        return self.skip(x) + y * self.attention(y.mean((2, 3)))[:, :, None, None]


class RobustCNN(nn.Module):
    """Return one spoof logit per waveform."""

    def __init__(self, channels: tuple[int, ...] = (32, 64, 96, 128), bands: int = 80, dropout: float = 0.3) -> None:
        super().__init__()
        self.frontend = FilterbankFrontend(bands)
        self.stem = nn.Conv2d(1, channels[0], 3, (1, 2), 1, bias=False)
        blocks, width = [], channels[0]
        for index, channel in enumerate(channels):
            blocks += [SEBlock(width, channel, 1 if index == 0 else 2), SEBlock(channel, channel, 1)]
            width = channel
        self.blocks = nn.Sequential(*blocks, nn.BatchNorm2d(width), nn.ReLU())
        self.project = nn.Sequential(nn.Conv1d(width * (bands // 8), 128, 1), nn.BatchNorm1d(128), nn.ReLU())
        self.attend = nn.Sequential(nn.Conv1d(128, 64, 1), nn.Tanh(), nn.Conv1d(64, 128, 1))
        self.classifier = nn.Sequential(nn.BatchNorm1d(256), nn.Dropout(dropout), nn.Linear(256, 1))

    def classify(self, features: torch.Tensor) -> torch.Tensor:
        """Score filterbank features, which training may have masked."""
        x = self.project(self.blocks(self.stem(features)).flatten(1, 2)).float()
        weight = self.attend(x).float().softmax(2)
        mean = (x * weight).sum(2)
        std = ((x.square() * weight).sum(2) - mean.square()).clamp_min(1e-5).sqrt()
        return self.classifier(torch.cat([mean, std], 1)).squeeze(-1)

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        return self.classify(self.frontend(wave))


class RobustDetector:
    """Score recordings with the improved Model B, prepared exactly as in its training and evaluation."""

    def __init__(self, checkpoint: str | Path, calibration: str | Path, device: torch.device) -> None:
        self.calibration = json.loads(Path(calibration).read_text(encoding="utf-8"))
        if file_sha256(checkpoint) != self.calibration["model"]["checkpoint_sha256"]:
            raise ValueError(f"Calibration does not match {checkpoint}. Run experiments/bplus_calibrate.py again.")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.device = device
        self.model = RobustCNN()
        self.model.load_state_dict(saved["state"])
        self.model.to(device).eval()
        config = load_config(Path(__file__).resolve().parents[1] / "config_modern.yaml")
        self.preprocess, self.seed = WaveformPreprocessor.from_config(config), config["seed"]

    @torch.inference_mode()
    def score(self, waveform: np.ndarray, condition: str, key: str) -> float:
        """Return the spoof logit for one decoded recording."""
        prepared = self.preprocess(waveform, condition=condition, rng=utterance_rng(self.seed, key))
        return self.model(torch.from_numpy(prepared)[None].to(self.device)).item()
