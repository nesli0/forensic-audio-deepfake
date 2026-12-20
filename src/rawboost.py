"""Seeded NumPy/SciPy re-implementation of RawBoost data augmentation.

Based on:
  H. Tak, M. Kamble, J. Patino, M. Todisco, and N. Evans,
  "RawBoost: A Raw Data Boosting and Augmentation Method Applied to Automatic
  Speaker Verification Anti-Spoofing," ICASSP 2022.
  Reference MIT implementation: https://github.com/TakHemlata/RawBoost-antispoofing
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import signal

Waveform = NDArray[np.float32]


def _uniform(rng: np.random.Generator, low: float, high: float) -> float:
    """Sample uniformly with ordered bounds even when low > high."""
    lo, hi = (low, high) if low <= high else (high, low)
    return float(rng.uniform(lo, hi))


def _gen_notch_coeffs(
    n_bands: int,
    min_f: float,
    max_f: float,
    min_bw: float,
    max_bw: float,
    min_coeff: int,
    max_coeff: int,
    min_g: float,
    max_g: float,
    fs: int,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Build cascaded random multi-band notch FIR coefficients normalized by gain."""
    b = np.array([1.0], dtype=np.float64)
    nyquist = fs / 2.0
    eps = 1.0 / 1000.0
    for _ in range(n_bands):
        fc = _uniform(rng, min_f, max_f)
        bw = _uniform(rng, min_bw, max_bw)
        c = int(_uniform(rng, min_coeff, max_coeff))
        if c % 2 == 0:
            c += 1
        f1 = fc - bw / 2.0
        f2 = fc + bw / 2.0
        if f1 <= 0.0:
            f1 = eps
        if f2 >= nyquist:
            f2 = nyquist - eps
        if f1 >= f2:
            if f1 >= nyquist - eps:
                f1 = max(eps, nyquist - 2.0 * eps)
                f2 = nyquist - eps
            else:
                f2 = min(nyquist - eps, f1 + eps)
        b = np.convolve(signal.firwin(c, [f1, f2], window="hamming", fs=fs), b)

    gain_db = _uniform(rng, min_g, max_g)
    _, response = signal.freqz(b, 1, fs=fs)
    peak = float(np.max(np.abs(response)))
    if peak > 0.0:
        b = (10.0 ** (gain_db / 20.0)) * b / peak
    return b


def _filter_fir(x: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    """Zero-pad, apply an FIR filter, and center-trim back to len(x)."""
    n_pad = len(b) + 1
    xpad = np.pad(x, (0, n_pad), mode="constant")
    y = signal.lfilter(b, 1.0, xpad)
    start = n_pad // 2
    return y[start : start + len(x)]


def _lnl_convolutive_noise(
    x: NDArray[np.float64],
    *,
    n_bands: int,
    min_f: float,
    max_f: float,
    min_bw: float,
    max_bw: float,
    min_coeff: int,
    max_coeff: int,
    min_g: float,
    max_g: float,
    min_bias: float,
    max_bias: float,
    n_f: int,
    fs: int,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Apply linear and nonlinear convolutive notch-filter distortion."""
    y = np.zeros_like(x, dtype=np.float64)
    cur_min_g = float(min_g)
    cur_max_g = float(max_g)
    for order in range(n_f):
        if order == 1:
            cur_min_g -= min_bias
            cur_max_g -= max_bias
        b = _gen_notch_coeffs(
            n_bands, min_f, max_f, min_bw, max_bw, min_coeff, max_coeff, cur_min_g, cur_max_g, fs, rng
        )
        y += _filter_fir(np.power(x, order + 1), b)
    y -= np.mean(y)
    peak = float(np.max(np.abs(y)))
    if peak > 1.0:
        y /= peak
    return y


def _isd_additive_noise(
    x: NDArray[np.float64], *, p_max: float, g_sd: float, rng: np.random.Generator
) -> NDArray[np.float64]:
    """Inject impulsive signal-dependent additive noise into a random sample subset."""
    beta = _uniform(rng, 0.0, p_max)
    y = x.copy()
    n_impulses = min(len(x), int(len(x) * beta / 100.0))
    if n_impulses > 0:
        indices = rng.permutation(len(x))[:n_impulses]
        f_r = (2.0 * rng.random(n_impulses) - 1.0) * (2.0 * rng.random(n_impulses) - 1.0)
        y[indices] = x[indices] + g_sd * x[indices] * f_r
    peak = float(np.max(np.abs(y)))
    if peak > 1.0:
        y /= peak
    return y


def _ssi_additive_noise(
    x: NDArray[np.float64],
    *,
    n_bands: int,
    min_f: float,
    max_f: float,
    min_bw: float,
    max_bw: float,
    min_coeff: int,
    max_coeff: int,
    min_g: float,
    max_g: float,
    snr_min: float,
    snr_max: float,
    fs: int,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Add stationary signal-independent coloured noise at a random SNR."""
    noise = rng.standard_normal(len(x))
    b = _gen_notch_coeffs(
        n_bands, min_f, max_f, min_bw, max_bw, min_coeff, max_coeff, min_g, max_g, fs, rng
    )
    noise = _filter_fir(noise, b)
    noise_peak = float(np.max(np.abs(noise)))
    if noise_peak > 0.0:
        noise = noise / noise_peak
    noise_norm = float(np.linalg.norm(noise, 2))
    x_norm = float(np.linalg.norm(x, 2))
    if noise_norm == 0.0 or x_norm == 0.0:
        return x.copy()
    snr = _uniform(rng, snr_min, snr_max)
    scaled = (noise / noise_norm) * x_norm / (10.0 ** (0.05 * snr))
    return x + scaled


def rawboost(
    waveform: ArrayLike,
    sample_rate: int,
    settings: Mapping[str, Any],
    rng: np.random.Generator | None = None,
) -> Waveform:
    """Apply RawBoost algorithm 4 (LnL+ISD+SSI) or 5 (LnL+ISD) to a mono waveform."""
    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")
    algo = settings["algo"]
    if isinstance(algo, bool) or algo not in {4, 5}:
        raise ValueError(f"Unsupported RawBoost algorithm {algo!r}; expected 4 or 5.")
    samples = np.asarray(waveform, dtype=np.float32)
    if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
        raise ValueError("Expected a nonempty, finite, one-dimensional mono waveform.")
    if not np.any(samples):
        return samples.copy()

    rng = np.random.default_rng(0) if rng is None else rng
    x = samples.astype(np.float64, copy=False)
    y = _lnl_convolutive_noise(
        x,
        n_bands=int(settings["n_bands"]),
        min_f=float(settings["min_f"]),
        max_f=float(settings["max_f"]),
        min_bw=float(settings["min_bw"]),
        max_bw=float(settings["max_bw"]),
        min_coeff=int(settings["min_coeff"]),
        max_coeff=int(settings["max_coeff"]),
        min_g=float(settings["min_g"]),
        max_g=float(settings["max_g"]),
        min_bias=float(settings["min_bias"]),
        max_bias=float(settings["max_bias"]),
        n_f=int(settings["n_f"]),
        fs=sample_rate,
        rng=rng,
    )
    y = _isd_additive_noise(y, p_max=float(settings["p"]), g_sd=float(settings["g_sd"]), rng=rng)
    if algo == 4:
        y = _ssi_additive_noise(
            y,
            n_bands=int(settings["n_bands"]),
            min_f=float(settings["min_f"]),
            max_f=float(settings["max_f"]),
            min_bw=float(settings["min_bw"]),
            max_bw=float(settings["max_bw"]),
            min_coeff=int(settings["min_coeff"]),
            max_coeff=int(settings["max_coeff"]),
            min_g=float(settings["min_g"]),
            max_g=float(settings["max_g"]),
            snr_min=float(settings["snr_min"]),
            snr_max=float(settings["snr_max"]),
            fs=sample_rate,
            rng=rng,
        )
    return y.astype(np.float32)
