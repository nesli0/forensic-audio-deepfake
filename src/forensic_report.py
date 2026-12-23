"""Create Markdown and JSON examination logs from calibrated CNN scores."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import shutil
import subprocess
from datetime import datetime, timezone
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

import soundfile as sf
import torch

from .dataset import utterance_rng
from .features import DEFAULT_CONFIG, FeatureExtractor, WaveformPreprocessor, load_audio, load_config
from .models import MODEL_MODES, load_cnn_checkpoint, resolve_device

CAUTION = (
    "Treat this result as an investigative lead, not standalone proof. "
    "Interpret it alongside provenance, channel conditions, and independent evidence. "
    "The likelihood ratio was calibrated on development audio and may transfer poorly to other channels."
)


def file_sha256(path: str | Path) -> str:
    """Hash the bytes of an audio file or checkpoint in bounded memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def likelihood_ratio(score: float, calibration: Mapping[str, float]) -> tuple[float, float]:
    """Return the spoof-to-genuine LR and its natural log."""
    log_lr = calibration["slope"] * score + calibration["log_lr_intercept"]
    return math.exp(max(-700.0, min(700.0, log_lr))), log_lr


def audio_metadata(path: Path) -> tuple[float, int]:
    """Read source duration and sample rate before waveform preprocessing."""
    try:
        info = sf.info(path)
        return info.duration, info.samplerate
    except sf.LibsndfileError as error:
        ffprobe = shutil.which("ffprobe")
        if ffprobe is None:
            raise ValueError(f"Install FFprobe on PATH to read source metadata for {path}.") from error
    result = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=sample_rate,duration:format=duration", "-of", "json", str(path.resolve())],
        capture_output=True, text=True, check=True,
    )
    metadata = json.loads(result.stdout)
    stream = metadata["streams"][0]
    duration = stream.get("duration")
    if duration in {None, "N/A"}:
        duration = metadata["format"]["duration"]
    return float(duration), int(stream["sample_rate"])


@lru_cache(maxsize=1)
def software_versions() -> dict[str, str]:
    """Record the runtime, installed project package versions, and available audio tools."""
    versions = {"python": platform.python_version(), "libsndfile": sf.__libsndfile_version__}
    for package in ("torch", "torchaudio", "numpy", "scipy", "scikit-learn", "librosa",
                    "soundfile", "matplotlib", "pandas", "PyYAML", "gradio", "transformers"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    for tool in ("ffmpeg", "ffprobe"):
        executable = shutil.which(tool)
        if executable:
            result = subprocess.run([executable, "-version"], capture_output=True, text=True, check=False)
            if result.returncode == 0 and result.stdout:
                versions[tool] = result.stdout.splitlines()[0]
    return versions


def write_forensic_report(
    audio_path: str | Path,
    output_dir: str | Path,
    model_calibration: Mapping[str, Any],
    raw_score: float,
    *,
    condition: str = "clean",
    expected_audio_hash: str | None = None,
) -> tuple[Path, Path]:
    """Write an examination log for a spoof-positive score and saved dev calibration."""
    audio_path = Path(audio_path)
    digest = file_sha256(audio_path)
    if expected_audio_hash is not None and digest != expected_audio_hash:
        raise ValueError("Audio changed during examination.")
    duration, sample_rate = audio_metadata(audio_path)
    if not math.isfinite(raw_score) or not math.isfinite(duration) or duration <= 0 or sample_rate <= 0:
        raise ValueError("The report requires a finite score and valid source audio metadata.")

    threshold = float(model_calibration["threshold"])
    lr, log_lr = likelihood_ratio(raw_score, model_calibration["lr_calibration"])
    timestamp = datetime.now(timezone.utc)
    examination = uuid4().hex
    report = {
        "schema_version": 1, "examination_id": examination, "timestamp_utc": timestamp.isoformat(),
        "file_name": audio_path.name, "sha256": digest, "duration_seconds": duration, "sample_rate_hz": sample_rate,
        "condition": condition, "model": dict(model_calibration["model"]), "operating_threshold": threshold,
        "raw_spoof_score": raw_score, "decision": "spoof_flag" if raw_score >= threshold else "no_spoof_flag",
        "likelihood_ratio_spoof_to_genuine": lr, "log_likelihood_ratio_spoof_to_genuine": log_lr,
        "clean_dev_metrics": dict(model_calibration["dev_metrics"]),
        "lr_calibration": dict(model_calibration["lr_calibration"]),
        "software_versions": dict(software_versions()), "caution": CAUTION,
    }
    scope = model_calibration.get("calibration_scope", "Clean development")
    report["calibration_scope"] = scope
    model = report["model"]
    dev = report["clean_dev_metrics"]
    versions = "\n".join(f"- {name} `{value}`" for name, value in report["software_versions"].items())
    markdown = (
        "# Forensic audio examination log\n\n"
        f"**Examination** `{examination}`  \n"
        f"**Timestamp (UTC)** `{report['timestamp_utc']}`  \n"
        f"**SHA-256** `{digest}`  \n"
        f"**Source duration** {duration:.4f} s  \n"
        f"**Source sample rate** {sample_rate} Hz  \n"
        f"**Analysis condition** `{condition}`\n\n"
        "## Model and result\n\n"
        f"- Model `{model['name']}`\n"
        f"- Checkpoint version `{model['checkpoint_version']}`\n"
        f"- Checkpoint SHA-256 `{model.get('checkpoint_sha256') or 'Unavailable'}`\n"
        f"- {scope} threshold `{threshold:.8g}`\n"
        f"- Raw spoof score `{raw_score:.8g}`\n"
        f"- Calibrated LR (spoof / genuine) `{lr:.8g}`\n"
        f"- Threshold result `{report['decision']}`\n\n"
        f"## {scope} operating characteristics\n\n"
        f"- EER {dev['eer_percent']:.4f}%\n"
        f"- False alarm rate {100 * dev['far_at_clean']:.4f}%\n"
        f"- Miss rate {100 * dev['miss_at_clean']:.4f}%\n\n"
        f"## Interpretation\n\n{CAUTION}\n\n"
        f"## Software versions\n\n{versions}\n"
    )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "_", model["name"].lower()).strip("_")
    stem = f"{slug}_{timestamp:%Y%m%dT%H%M%S}_{examination[:12]}"
    markdown_path, json_path = destination / f"{stem}.md", destination / f"{stem}.json"
    json_text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    markdown_path.write_text(markdown, encoding="utf-8")
    json_path.write_text(json_text, encoding="utf-8")
    return markdown_path, json_path


def examine_audio(
    audio_path: str | Path,
    checkpoint_path: str | Path,
    model_calibration: Mapping[str, Any],
    output_dir: str | Path,
    *,
    condition: str = "clean",
    device: str | torch.device = "auto",
) -> tuple[Path, Path]:
    """Score a local recording with a verified CNN checkpoint and write its report."""
    checkpoint_hash = model_calibration["model"]["checkpoint_sha256"]
    if file_sha256(checkpoint_path) != checkpoint_hash:
        raise ValueError("Checkpoint hash differs from the checkpoint used for calibration. Run evaluation again.")
    target = resolve_device(device) if isinstance(device, str) else device
    model, checkpoint = load_cnn_checkpoint(checkpoint_path, target)
    if file_sha256(checkpoint_path) != checkpoint_hash:
        raise ValueError("Checkpoint changed while it was being loaded.")
    config = checkpoint["config"]
    preprocessor = WaveformPreprocessor.from_config(config)
    features = FeatureExtractor.from_config(config)
    digest = file_sha256(audio_path)
    waveform = load_audio(audio_path, preprocessor.sample_rate)
    prepared = preprocessor(waveform, condition=condition, rng=utterance_rng(config["seed"], digest))
    with torch.inference_mode():
        score = model(torch.from_numpy(features(prepared)).unsqueeze(0).to(target)).item()
    return write_forensic_report(
        audio_path, output_dir, model_calibration, score, condition=condition, expected_audio_hash=digest
    )


def main() -> None:
    """Generate an examination report using calibration from a completed evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--model", choices=tuple(MODEL_MODES), required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--condition", default="clean")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.condition not in config["evaluation"]["conditions"]:
        parser.error(f"Unknown analysis condition {args.condition!r}.")
    calibration_path = args.calibration or Path(config["paths"]["results_dir"]) / "calibration.json"
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))["models"][args.model]
    reports = examine_audio(
        args.audio, config["paths"][f"{args.model}_checkpoint"], calibration, config["paths"]["reports_dir"],
        condition=args.condition, device=args.device,
    )
    for path in reports:
        print(path)


if __name__ == "__main__":
    main()
