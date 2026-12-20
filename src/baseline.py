"""Score ASVspoof LA with official AASIST weights or a wav2vec 2.0 classifier."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn
from torch.utils.data import DataLoader

from .dataset import AudioDataset, load_asvspoof_manifests
from .features import DEFAULT_CONFIG, WaveformPreprocessor, load_config
from .models import resolve_device
from .train import binary_metrics

AASIST_NUM_SAMPLES = 64600


def baseline_preprocessor(config: Mapping[str, Any], backend: str) -> WaveformPreprocessor:
    """Build the waveform preprocessor expected by the chosen baseline backend."""
    normal = WaveformPreprocessor.from_config(config)
    if backend == "aasist":
        return WaveformPreprocessor(
            sample_rate=normal.sample_rate,
            duration_seconds=AASIST_NUM_SAMPLES / normal.sample_rate,
            crop="start",
            channel=normal.channel,
            pad="repeat",
        )
    if backend == "wav2vec2":
        return normal
    raise ValueError(f"Unknown baseline backend {backend!r}.")


class AASISTBaseline:
    """Adapt the upstream architecture to the shared, spoof-positive score API."""

    def __init__(self, model: nn.Module, num_samples: int, device: torch.device) -> None:
        self.model = model.to(device).eval()
        self.num_samples = num_samples
        self.device = device

    @torch.inference_mode()
    def score(self, waveforms: torch.Tensor) -> torch.Tensor:
        """Return the negative upstream bona fide logit for each input."""
        if waveforms.ndim != 2 or waveforms.shape[-1] != self.num_samples:
            raise ValueError(
                f"AASIST requires 2-D waveform batches of length {self.num_samples}, got {tuple(waveforms.shape)}."
            )
        _, logits = self.model(waveforms.to(self.device))
        return -logits[:, 1].float().cpu()


def _load_aasist(settings: Mapping[str, Any], device: torch.device) -> AASISTBaseline:
    architecture = Path(settings["aasist_repo"]) / "models" / "AASIST.py"
    config_path = Path(settings["aasist_config"])
    checkpoint_path = Path(settings["aasist_checkpoint"])
    missing = [str(path) for path in (architecture, config_path, checkpoint_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing official AASIST files: {', '.join(missing)}. "
            "Clone https://github.com/clovaai/aasist to the configured location or select --backend wav2vec2."
        )
    settings = json.loads(config_path.read_text(encoding="utf-8"))["model_config"]
    spec = importlib.util.spec_from_file_location("official_aasist", architecture)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import the official AASIST architecture from {architecture}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.Model(settings)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return AASISTBaseline(model, int(settings["nb_samp"]), device)


class Wav2Vec2Baseline:
    """Score fixed-length, 16 kHz waveforms with a pinned Hugging Face model."""

    def __init__(self, settings: Mapping[str, Any], device: torch.device) -> None:
        try:
            from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
        except ImportError as error:
            raise ImportError("The wav2vec2 baseline requires Transformers. See the baseline setup in README.md.") from error

        model_id = settings["wav2vec2_model"]
        options = {"revision": settings["wav2vec2_revision"], "trust_remote_code": False}
        self.extractor = AutoFeatureExtractor.from_pretrained(model_id, **options)
        self.model = AutoModelForAudioClassification.from_pretrained(
            model_id, use_safetensors=True, **options
        ).to(device).eval()
        labels = {str(label).strip().lower(): int(index) for index, label in self.model.config.id2label.items()}
        spoof = [labels[label] for label in ("spoof", "fake", "synthetic") if label in labels]
        genuine = [labels[label] for label in ("bonafide", "bona fide", "real", "genuine") if label in labels]
        if self.model.config.num_labels != 2 or len(spoof) != 1 or len(genuine) != 1 or spoof == genuine:
            raise ValueError(f"Expected an explicit genuine/spoof label mapping for {model_id}, got {labels}.")
        self.spoof_index = spoof[0]
        self.genuine_index = genuine[0]
        self.device = device

    @torch.inference_mode()
    def score(self, waveforms: torch.Tensor) -> torch.Tensor:
        """Return spoof log odds in batch order."""
        inputs = self.extractor(
            list(waveforms.cpu().numpy()), sampling_rate=16000, padding=True, return_tensors="pt"
        ).to(self.device)
        logits = self.model(**inputs).logits
        return (logits[:, self.spoof_index] - logits[:, self.genuine_index]).float().cpu()


def load_baseline(
    config: Mapping[str, Any], backend: str, device: torch.device
) -> AASISTBaseline | Wav2Vec2Baseline:
    """Load one pretrained model for reuse across evaluation conditions."""
    if config["audio"]["sample_rate"] != 16000:
        raise ValueError("The pretrained baselines require 16 kHz waveforms.")
    if backend == "aasist":
        return _load_aasist(config["baseline"], device)
    if backend == "wav2vec2":
        return Wav2Vec2Baseline(config["baseline"], device)
    raise ValueError(f"Unknown baseline backend {backend!r}.")


def main() -> None:
    """Evaluate a single official split and condition and print its metrics as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--backend", choices=("aasist", "wav2vec2"), default="aasist")
    parser.add_argument("--split", choices=("dev", "eval"), default="eval")
    parser.add_argument("--condition", default="clean")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.condition not in config["evaluation"]["conditions"]:
        parser.error(f"Unknown evaluation condition {args.condition!r}.")
    manifests = load_asvspoof_manifests(args.dataset_root or config["dataset"]["root"])
    prep = baseline_preprocessor(config, args.backend)
    data = AudioDataset.from_config(
        manifests[args.split], config, condition=args.condition,
        include_features=False, include_waveform=False, baseline_preprocessor=prep,
    )
    baseline = load_baseline(config, args.backend, resolve_device(args.device))
    workers = config["training"]["num_workers"]
    loader = DataLoader(
        data, batch_size=config["evaluation"].get("baseline_batch_size", 16), num_workers=workers,
        prefetch_factor=1 if workers else None,
    )
    labels, scores = [], []
    for batch in loader:
        labels.append(batch["label"])
        scores.append(baseline.score(batch["baseline_waveform"]))
    metrics = binary_metrics(torch.cat(labels).numpy(), torch.cat(scores).numpy())
    print(json.dumps({"baseline": args.backend, "split": args.split, "condition": args.condition, **metrics}, indent=2))


if __name__ == "__main__":
    main()
