"""Local Gradio prototype for comparing calibrated CNNs on one recording."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import torch
from matplotlib.figure import Figure

from src.dataset import utterance_rng
from src.features import (
    DEFAULT_CONFIG,
    FeatureExtractor,
    WaveformPreprocessor,
    load_audio,
    load_config,
)
from src.forensic_report import (
    CAUTION,
    file_sha256,
    likelihood_ratio,
    write_forensic_report,
)
from src.models import MODEL_MODES, load_cnn_checkpoint, resolve_device

MODEL_LABELS = {
    "model_a": "Model A · Clean",
    "model_b": "Model B · Telephone",
    "model_c": "Model C · RawBoost",
}


class AudioComparison:
    """Load verified checkpoints once and apply the same waveform to all detectors."""

    def __init__(self, config: Mapping[str, Any], device_name: str = "auto") -> None:
        self.device = resolve_device(device_name)
        paths = config["paths"]
        calibration_path = Path(paths["results_dir"]) / "calibration.json"
        if not calibration_path.is_file():
            raise FileNotFoundError(f"Run python -m src.evaluate to create {calibration_path}.")
        artifact = json.loads(calibration_path.read_text(encoding="utf-8"))
        if artifact.get("schema_version") != 1:
            raise ValueError("Unsupported calibration format. Run evaluation again.")
        self.calibration = artifact["models"]
        self.models: dict[str, torch.nn.Module] = {}
        for key, mode in MODEL_MODES.items():
            if key == "model_c" and f"{key}_checkpoint" not in paths:
                continue
            if key not in self.calibration:
                raise ValueError(f"Calibration is missing {key}. Run evaluation again.")
            checkpoint_path = Path(paths[f"{key}_checkpoint"])
            expected_hash = self.calibration[key]["model"]["checkpoint_sha256"]
            if file_sha256(checkpoint_path) != expected_hash:
                raise ValueError(f"Calibration does not match {checkpoint_path}. Run evaluation again.")
            model, checkpoint = load_cnn_checkpoint(checkpoint_path, self.device)
            if checkpoint["mode"] != mode or file_sha256(checkpoint_path) != expected_hash:
                raise ValueError(f"Unexpected checkpoint for {key}. Run evaluation again.")
            for field in ("audio", "features", "degradations", "seed"):
                if checkpoint["config"][field] != config[field]:
                    raise ValueError(f"The current {field} configuration differs from {key}'s checkpoint.")
            self.models[key] = model
        self.training_data = "ASVspoof 2019 LA"
        if config["dataset"].get("in_the_wild_training", False):
            self.training_data += " + In-the-Wild"
        if config["dataset"].get("mlaad_training", False):
            self.training_data += " + MLAAD"
        self.preprocess = WaveformPreprocessor.from_config(config)
        self.extract = FeatureExtractor.from_config(config)
        self.seed = config["seed"]
        self.report_dir = Path(paths["reports_dir"]).resolve()

    def _spectrogram(self, waveform: np.ndarray) -> Figure:
        power = 10 * np.log10(np.maximum(self.extract.power_spectrogram(waveform), 1e-10))
        maximum = float(power.max())
        frame_seconds = self.extract.hop_length / self.preprocess.sample_rate
        fig = Figure(figsize=(8.5, 3.4), layout="constrained")
        axis = fig.subplots()
        image = axis.imshow(
            power, origin="lower", aspect="auto", cmap="magma", vmin=maximum - 75, vmax=maximum,
            extent=(0, power.shape[1] * frame_seconds, 0, self.preprocess.sample_rate / 2000),
        )
        axis.set(xlabel="Time (s)", ylabel="Frequency (kHz)")
        fig.colorbar(image, ax=axis, label="STFT power (dB)")
        return fig

    @torch.inference_mode()
    def analyze(self, audio_path: str | Path, simulate: bool) -> tuple[list[list[str]], Figure, list[str]]:
        """Compare all models and create separate Markdown/JSON logs."""
        path = Path(audio_path)
        digest = file_sha256(path)
        condition = "full_telephony" if simulate else "clean"
        waveform = load_audio(path, self.preprocess.sample_rate)
        prepared = self.preprocess(waveform, condition=condition, rng=utterance_rng(self.seed, digest))
        features = torch.from_numpy(self.extract(prepared)).unsqueeze(0).to(self.device)
        rows = [[label] for label in ("Raw spoof score", "Clean decision threshold",
                                     "Calibrated LR (spoof / genuine)", "Threshold result")]
        reports = []
        for key, model in self.models.items():
            calibration = self.calibration[key]
            score = model(features).item()
            threshold = calibration["threshold"]
            lr, _ = likelihood_ratio(score, calibration["lr_calibration"])
            values = (f"{score:.6g}", f"{threshold:.6g}", f"{lr:.6g}",
                      "Spoof flagged" if score >= threshold else "No spoof flag")
            for row, value in zip(rows, values):
                row.append(value)
            reports.extend(str(report) for report in write_forensic_report(
                path, self.report_dir, calibration, score, condition=condition, expected_audio_hash=digest
            ))
        return rows, self._spectrogram(prepared), reports


def build_app(comparison: AudioComparison) -> gr.Blocks:
    """Build the upload, microphone, model comparison, and report interface."""
    def analyze(path: str | None, simulate: bool) -> tuple[list[list[str]], Figure, list[str]]:
        if not path:
            raise gr.Error("Upload a file or make a recording first.")
        try:
            return comparison.analyze(path, simulate)
        except (OSError, RuntimeError, ValueError) as error:
            raise gr.Error(str(error)) from error

    with gr.Blocks(
        title="Forensic Audio Comparison",
        theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"),
        analytics_enabled=False,
    ) as demo:
        gr.Markdown("# Forensic Audio Comparison")
        gr.Markdown(f"Training data: {comparison.training_data}")
        with gr.Row(equal_height=False):
            with gr.Column(scale=2, min_width=280):
                audio = gr.Audio(label="Recording", sources=["upload", "microphone"], type="filepath",
                                 format=None, editable=False)
                simulate = gr.Checkbox(label="Simulate telephone channel")
                analyze_button = gr.Button("Analyze recording", variant="primary")
                reports = gr.File(label="Download examination reports", file_count="multiple", interactive=False)
            with gr.Column(scale=3, min_width=360):
                headers = ["Measurement", *(MODEL_LABELS[key] for key in comparison.models)]
                comparison_table = gr.Dataframe(
                    headers=headers,
                    datatype=["str"] * len(headers), interactive=False, label="Model comparison",
                )
                spectrogram = gr.Plot(label="Analyzed spectrogram")
                gr.Markdown(CAUTION)
        analyze_button.click(
            analyze, inputs=[audio, simulate], outputs=[comparison_table, spectrogram, reports], api_name="analyze"
        )
    return demo


def main() -> None:
    """Start the local Gradio application."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    comparison = AudioComparison(load_config(args.config), args.device)
    build_app(comparison).launch(
        server_name="127.0.0.1", server_port=args.port, share=False, allowed_paths=[str(comparison.report_dir)]
    )


if __name__ == "__main__":
    main()
