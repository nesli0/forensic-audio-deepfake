"""Seeded waveform simulations for narrowband telephone conditions."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import fft, signal

Waveform = NDArray[np.float32]
DEGRADED_CONDITIONS = ("bandpass_8khz", "mulaw", "noise_10db", "short_2s", "full_telephony")


def mono_waveform(waveform: ArrayLike) -> Waveform:
    """Validate a nonempty, finite mono waveform and convert it to float32."""
    samples = np.asarray(waveform, dtype=np.float32)
    if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
        raise ValueError("Expected a nonempty, finite, one-dimensional mono waveform.")
    return samples


def resample_waveform(waveform: Waveform, sample_rate: int, target_rate: int) -> Waveform:
    """Resample mono audio with an anti-aliasing polyphase filter."""
    if sample_rate <= 0 or target_rate <= 0:
        raise ValueError("Sample rates must be positive.")
    if sample_rate == target_rate:
        return waveform
    return signal.resample_poly(waveform, target_rate, sample_rate)


@lru_cache(maxsize=16)
def _bandpass_sos(sample_rate: int, low_hz: float, high_hz: float, order: int) -> NDArray:
    return signal.butter(order, (low_hz, high_hz), btype="bandpass", fs=sample_rate, output="sos")


def _to_narrowband(
    waveform: Waveform,
    sample_rate: int,
    low_hz: float,
    high_hz: float,
    telephone_rate: int,
    order: int,
) -> Waveform:
    if not 0 < low_hz < high_hz < telephone_rate / 2 < sample_rate / 2:
        raise ValueError("Telephone cutoffs must fall below telephone and input Nyquist frequencies.")
    sos = _bandpass_sos(sample_rate, low_hz, high_hz, order)
    pad_length = min(3 * (2 * len(sos) + 1), len(waveform) - 1)
    filtered = signal.sosfiltfilt(sos, waveform, padlen=pad_length).astype(np.float32)
    return resample_waveform(filtered, sample_rate, telephone_rate)


def telephone_bandpass(
    waveform: ArrayLike,
    sample_rate: int = 16000,
    *,
    low_hz: float = 300.0,
    high_hz: float = 3400.0,
    telephone_rate: int = 8000,
    order: int = 4,
) -> Waveform:
    """Band-limit with a Butterworth filter and simulate an 8 kHz round trip."""
    samples = mono_waveform(waveform)
    narrowband = _to_narrowband(samples, sample_rate, low_hz, high_hz, telephone_rate, order)
    return resample_waveform(narrowband, telephone_rate, sample_rate)[: len(samples)]


def mulaw_codec(waveform: ArrayLike, *, mu: float = 255.0) -> Waveform:
    """Encode μ-law with one sign bit and seven magnitude bits, then decode."""
    if not np.isfinite(mu) or mu <= 0:
        raise ValueError("μ-law compression requires a finite, positive mu.")
    samples = np.clip(mono_waveform(waveform), -1.0, 1.0)
    log_mu = np.log1p(mu)
    compressed = np.log1p(mu * np.abs(samples)) / log_mu
    magnitude = np.rint(compressed * 127.0).astype(np.uint8)
    sign_bit = np.signbit(samples).astype(np.uint8) << 7
    encoded = sign_bit | magnitude
    quantized = (encoded & 0x7F).astype(np.float32) / 127.0
    decoded = np.expm1(quantized * log_mu) / mu
    return np.where(encoded & 0x80, -decoded, decoded).astype(np.float32)


def add_noise(
    waveform: ArrayLike,
    snr_db: float = 10.0,
    *,
    color: str = "white",
    rng: np.random.Generator | None = None,
) -> Waveform:
    """Mix white or pink noise at a specified RMS SNR, with no clipping."""
    if color not in {"white", "pink"} or not np.isfinite(snr_db):
        raise ValueError("Use white or pink noise and a finite SNR in dB.")
    samples = mono_waveform(waveform)
    rms = np.sqrt(np.mean(np.square(samples, dtype=np.float64)))
    if rms == 0:
        return samples.copy()

    rng = np.random.default_rng(0) if rng is None else rng
    noise = rng.standard_normal(len(samples))
    if color == "pink" and len(noise) > 1:
        spectrum = fft.rfft(noise)
        spectrum[0] = 0
        spectrum[1:] /= np.sqrt(fft.rfftfreq(len(noise))[1:])
        noise = fft.irfft(spectrum, n=len(samples))

    noise_rms = np.sqrt(np.mean(noise**2))
    target_rms = rms * 10.0 ** (-snr_db / 20.0)
    return (samples + noise * (target_rms / noise_rms)).astype(np.float32)


def crop_waveform(
    waveform: Waveform,
    length: int,
    *,
    crop: str = "center",
    rng: np.random.Generator | None = None,
) -> Waveform:
    """Take a centered or seeded random window, retaining shorter inputs as-is."""
    if length <= 0 or crop not in {"center", "random"}:
        raise ValueError("Use a positive crop length and a center or random crop.")
    slack = len(waveform) - length
    if slack <= 0:
        return waveform
    start = slack // 2
    if crop == "random":
        rng = np.random.default_rng(0) if rng is None else rng
        start = int(rng.integers(slack + 1))
    return waveform[start : start + length]


def short_clip(
    waveform: ArrayLike,
    sample_rate: int = 16000,
    *,
    duration_seconds: float = 2.0,
    crop: str = "center",
    rng: np.random.Generator | None = None,
) -> Waveform:
    """Crop a short waveform window. The model preprocessor handles final padding."""
    return crop_waveform(mono_waveform(waveform), round(sample_rate * duration_seconds), crop=crop, rng=rng)


def full_telephony(
    waveform: ArrayLike,
    sample_rate: int = 16000,
    *,
    low_hz: float = 300.0,
    high_hz: float = 3400.0,
    telephone_rate: int = 8000,
    order: int = 4,
    mu: float = 255.0,
    snr_range_db: tuple[float, float] = (10.0, 15.0),
    color: str = "white",
    rng: np.random.Generator | None = None,
) -> Waveform:
    """Apply the bandpass, μ-law and noise at 8 kHz, then restore the input rate."""
    rng = np.random.default_rng(0) if rng is None else rng
    samples = mono_waveform(waveform)
    narrowband = _to_narrowband(samples, sample_rate, low_hz, high_hz, telephone_rate, order)
    decoded = mulaw_codec(narrowband, mu=mu)
    snr_db = float(rng.uniform(*snr_range_db))
    noisy = add_noise(decoded, snr_db, color=color, rng=rng)
    return resample_waveform(noisy, telephone_rate, sample_rate)[: len(samples)]


@dataclass(frozen=True)
class ChannelDegradation:
    """Apply named evaluation conditions or sample a training augmentation."""

    sample_rate: int
    settings: Mapping[str, Any]
    augmentation: Mapping[str, Any]

    def __post_init__(self) -> None:
        probability = self.augmentation["probability"]
        conditions = self.augmentation["conditions"]
        if not 0 <= probability <= 1 or not conditions or set(conditions) - set(DEGRADED_CONDITIONS):
            raise ValueError("Set an augmentation probability in [0, 1] and known degradation conditions.")

    def apply(self, waveform: Waveform, condition: str, rng: np.random.Generator) -> Waveform:
        """Apply a reproducible condition to a waveform at the configured sample rate."""
        augmented = condition == "augmented"
        if augmented:
            if rng.random() >= self.augmentation["probability"]:
                return waveform
            condition = str(rng.choice(self.augmentation["conditions"]))
        if condition == "clean":
            return waveform
        if condition == "mulaw":
            return mulaw_codec(waveform, mu=self.settings["mu"])
        if condition == "short_2s":
            crop = self.augmentation["short_crop"] if augmented else self.settings["short_crop"]
            return short_clip(
                waveform, self.sample_rate, duration_seconds=self.settings["short_seconds"], crop=crop, rng=rng
            )

        color = self.settings["noise_color"]
        if augmented and condition in {"noise_10db", "full_telephony"}:
            color = str(rng.choice(self.augmentation["noise_colors"]))
        if condition == "noise_10db":
            snr_db = self.settings["evaluation_noise_snr_db"]
            if augmented:
                snr_db = float(rng.choice(self.augmentation["noise_snrs_db"]))
            return add_noise(waveform, snr_db, color=color, rng=rng)

        telephone = self.settings["telephone"]
        bandpass = {
            "low_hz": telephone["low_hz"],
            "high_hz": telephone["high_hz"],
            "telephone_rate": telephone["sample_rate"],
            "order": telephone["filter_order"],
        }
        if condition == "bandpass_8khz":
            return telephone_bandpass(waveform, self.sample_rate, **bandpass)
        if condition == "full_telephony":
            snr_min, snr_max = self.settings["full_telephony_snr_db"]
            return full_telephony(
                waveform,
                self.sample_rate,
                **bandpass,
                mu=self.settings["mu"],
                snr_range_db=(snr_min, snr_max),
                color=color,
                rng=rng,
            )
        raise ValueError(f"Unknown degradation condition {condition!r}.")
