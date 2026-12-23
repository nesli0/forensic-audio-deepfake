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
from src.interface import CSS_PATH, FORCE_LIGHT, build_theme, evidence_panel, header
from src.models import MODEL_MODES, load_cnn_checkpoint, resolve_device
from src.robust_cnn import RobustDetector

MODEL_LABELS = {
    "model_a": "Model A · Clean",
    "model_b": "Model B · Telephone",
    "model_b_plus": "Model B · Improved",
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
        self.improved = None
        improved_path = paths.get("model_b_plus_checkpoint")
        if improved_path and Path(improved_path).is_file():
            self.improved = RobustDetector(improved_path, paths["model_b_plus_calibration"], self.device)
            self.calibration["model_b_plus"] = self.improved.calibration
        elif improved_path:
            print(f"Improved Model B is not shown because {improved_path} is missing.")
        loaded = {*self.models, *(["model_b_plus"] if self.improved else [])}
        self.names = {key: label for key, label in MODEL_LABELS.items() if key in loaded}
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
        fig = Figure(figsize=(10, 2.7), layout="constrained")
        axis = fig.subplots()
        image = axis.imshow(
            power, origin="lower", aspect="auto", cmap="gray_r", vmin=maximum - 75, vmax=maximum,
            extent=(0, power.shape[1] * frame_seconds, 0, self.preprocess.sample_rate / 2000),
        )
        axis.set(xlabel="Time (s)", ylabel="Frequency (kHz)")
        axis.spines[["top", "right"]].set_visible(False)
        fig.colorbar(image, ax=axis, label="STFT power (dB)").outline.set_visible(False)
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
        rows = [[label] for label in ("Raw spoof score", "Decision threshold",
                                     "Calibrated LR (spoof / genuine)", "Threshold result")]
        reports = []
        for key in self.names:
            calibration = self.calibration[key]
            if key == "model_b_plus":
                score = self.improved.score(waveform, condition, digest)
            else:
                score = self.models[key](features).item()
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
    empty_panel = evidence_panel(comparison.names, comparison.calibration)

    def analyze(path: str | None, simulate: bool) -> tuple[list[list[str]], Figure, list[str], str]:
        if not path:
            raise gr.Error("Upload a file or make a recording first.")
        try:
            rows, figure, files = comparison.analyze(path, simulate)
        except (OSError, RuntimeError, ValueError) as error:
            raise gr.Error(str(error)) from error
        scores = [float(value) for value in rows[0][1:]]
        return rows, figure, files, evidence_panel(comparison.names, comparison.calibration, scores, simulate)

    with gr.Blocks(
        title="Forensic Audio Comparison", theme=build_theme(), css_paths=CSS_PATH, js=FORCE_LIGHT,
        analytics_enabled=False,
    ) as demo:
        extra = " (improved Model B also used MLAAD)" if comparison.improved else ""
        gr.HTML(header(comparison.training_data + extra))
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=300):
                audio = gr.Audio(label="Recording", sources=["upload", "microphone"], type="filepath",
                                 format=None, editable=False)
                simulate = gr.Checkbox(label="Simulate telephone channel", elem_id="telephone")
                analyze_button = gr.Button("Analyze recording", variant="primary", elem_id="analyze")
                reports = gr.File(label="Examination reports", file_count="multiple", interactive=False,
                                  elem_id="reports")
                gr.Markdown(CAUTION, elem_id="caution")
            with gr.Column(scale=3, min_width=360):
                evidence = gr.HTML(empty_panel)
                spectrogram = gr.Plot(label="Voiceprint of the analyzed signal", elem_id="voiceprint")
                headers = ["Measurement", *comparison.names.values()]
                comparison_table = gr.Dataframe(
                    headers=headers, datatype=["str"] * len(headers), interactive=False, wrap=True,
                    label="Measurements", elem_id="measurements",
                )
        outputs = [comparison_table, spectrogram, reports, evidence]
        analyze_button.click(analyze, inputs=[audio, simulate], outputs=outputs, api_name="analyze")
        # A result must never sit beside a different recording or channel setting.
        gr.on([audio.change, simulate.change], lambda: (None, None, None, empty_panel), outputs=outputs,
              show_progress="hidden", api_name=False)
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
