"""Audio decoding, fixed-length waveform preparation, and CNN feature extraction."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import soundfile as sf
import yaml
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray
from scipy import fft, signal

from .degradations import ChannelDegradation, Waveform, crop_waveform, mono_waveform, resample_waveform

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Read the project's YAML configuration as a mapping."""
    with Path(path).open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {path}.")
    return config


def load_audio(path: str | Path, sample_rate: int = 16000) -> Waveform:
    """Decode a local audio file, convert to mono, and resample to the target rate."""
    audio_path = Path(path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")

    try:
        samples, source_rate = sf.read(audio_path, dtype="float32", always_2d=True)
    except sf.LibsndfileError as error:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise ValueError(
                f"SoundFile could not decode {audio_path}. Install FFmpeg on PATH for additional codecs."
            ) from error
        process = subprocess.run(
            [
                ffmpeg, "-nostdin", "-v", "error", "-i", str(audio_path.resolve()),
                "-map", "0:a:0", "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "pipe:1",
            ],
            capture_output=True,
            check=False,
        )
        if process.returncode:
            message = process.stderr.decode(errors="replace").strip()
            raise ValueError(f"FFmpeg could not decode {audio_path}: {message}") from error
        return mono_waveform(np.frombuffer(process.stdout, dtype="<f4")).copy()

    waveform = mono_waveform(samples.mean(axis=1))
    return resample_waveform(waveform, source_rate, sample_rate)


@dataclass(frozen=True)
class WaveformPreprocessor:
    """Prepare the same fixed-length waveform for training, evaluation, and the app."""

    sample_rate: int
    duration_seconds: float
    crop: str
    channel: ChannelDegradation

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> WaveformPreprocessor:
        """Construct configured waveform preparation and channel transforms."""
        audio = config["audio"]
        sample_rate = audio["sample_rate"]
        channel = ChannelDegradation(sample_rate, config["degradations"], config["augmentation"])
        return cls(sample_rate, audio["duration_seconds"], audio["crop"], channel)

    @property
    def num_samples(self) -> int:
        """Return the model input length in samples."""
        return round(self.sample_rate * self.duration_seconds)

    def __call__(
        self,
        waveform: Waveform,
        *,
        condition: str = "clean",
        rng: np.random.Generator | None = None,
    ) -> Waveform:
        """Crop a common source window, apply the channel, and right-pad with zeros."""
        rng = np.random.default_rng(0) if rng is None else rng
        source = crop_waveform(mono_waveform(waveform), self.num_samples, crop=self.crop, rng=rng)
        transformed = self.channel.apply(source, condition, rng)
        missing = self.num_samples - len(transformed)
        return np.pad(transformed, (0, missing)) if missing else transformed


class FeatureExtractor:
    """Extract float32 LFCC or log-mel features in (channel, bin, frame) order."""

    def __init__(self, sample_rate: int, settings: Mapping[str, Any]) -> None:
        self.kind = settings["type"]
        self.n_fft = settings["n_fft"]
        self.win_length = settings["win_length"]
        self.hop_length = settings["hop_length"]
        self.n_lfcc = settings["n_lfcc"]
        self.log_floor = settings["log_floor"]
        if self.kind not in {"lfcc", "log_mel"}:
            raise ValueError("Feature type must be lfcc or log_mel.")
        if sample_rate <= 0 or not 0 < self.hop_length <= self.win_length <= self.n_fft:
            raise ValueError("Use a positive sample rate and positive hop/window/FFT sizes in ascending order.")
        if not np.isfinite(self.log_floor) or self.log_floor <= 0:
            raise ValueError("Use a positive, finite log floor.")

        n_bands = settings["n_mels"] if self.kind == "log_mel" else settings["n_linear_filters"]
        if n_bands < 1 or (self.kind == "lfcc" and not 0 < self.n_lfcc <= n_bands):
            raise ValueError("Feature bands must be positive, with at most one LFCC per filter.")

        self.frequencies_hz = fft.rfftfreq(self.n_fft, d=1.0 / sample_rate)
        self.window = signal.windows.hann(self.win_length, sym=False).astype(np.float32)
        self.filterbank = self._filterbank(n_bands, settings["f_min_hz"], settings["f_max_hz"], sample_rate)

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> FeatureExtractor:
        """Construct feature extraction from the shared audio and feature settings."""
        return cls(config["audio"]["sample_rate"], config["features"])

    def _filterbank(self, n_bands: int, f_min: float, f_max: float, sample_rate: int) -> NDArray[np.float32]:
        if not 0 <= f_min < f_max <= sample_rate / 2:
            raise ValueError("Feature filter bounds must fall between zero and Nyquist.")
        if self.kind == "log_mel":
            mel_min, mel_max = 2595.0 * np.log10(1.0 + np.array([f_min, f_max]) / 700.0)
            mel_edges = np.linspace(mel_min, mel_max, n_bands + 2)
            edges = 700.0 * (10.0 ** (mel_edges / 2595.0) - 1.0)
        else:
            edges = np.linspace(f_min, f_max, n_bands + 2)

        left, center, right = edges[:-2, None], edges[1:-1, None], edges[2:, None]
        rising = (self.frequencies_hz - left) / (center - left)
        falling = (right - self.frequencies_hz) / (right - center)
        bank = np.clip(np.minimum(rising, falling), 0.0, 1.0).astype(np.float32)
        if not bank.any(axis=1).all():
            raise ValueError("Some filters contain no FFT bins. Increase n_fft or reduce the number of bands.")
        return bank

    def power_spectrogram(self, waveform: Waveform) -> NDArray[np.float32]:
        """Return the one-sided, Hann-windowed STFT power in (frequency, frame) order."""
        samples = mono_waveform(waveform)
        if len(samples) < self.win_length:
            samples = np.pad(samples, (0, self.win_length - len(samples)))
        frames = sliding_window_view(samples, self.win_length)[:: self.hop_length]
        spectrum = fft.rfft(frames * self.window, n=self.n_fft, axis=-1)
        return (spectrum.real**2 + spectrum.imag**2).T

    def __call__(self, waveform: Waveform) -> NDArray[np.float32]:
        """Return a single-channel feature map for the given prepared waveform."""
        power = self.power_spectrogram(waveform)
        energies = np.einsum("bf,ft->bt", self.filterbank, power)
        features = np.log(np.maximum(energies, self.log_floor))
        if self.kind == "lfcc":
            features = fft.dct(features, type=2, axis=0, norm="ortho")[: self.n_lfcc]
        return np.ascontiguousarray(features[None, :, :], dtype=np.float32)
