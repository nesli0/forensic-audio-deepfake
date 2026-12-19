"""Compare centered-window and multi-window inference without retraining."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .dataset import AudioRecord, load_asvspoof_manifests, utterance_rng
from .evaluate import fit_lr_calibration, summarize_scores
from .features import DEFAULT_CONFIG, FeatureExtractor, WaveformPreprocessor, load_audio, load_config
from .forensic_report import file_sha256
from .models import ForensicAudioCNN, load_cnn_checkpoint, resolve_device
from .train import seed_everything


def window_starts(length: int, window_size: int, hop_size: int) -> tuple[int, ...]:
    """Cover a recording with overlapping windows, including its original center."""
    if length <= 0 or not 0 < hop_size <= window_size:
        raise ValueError("Require nonempty audio and a positive hop no greater than the window.")
    last = max(0, length - window_size)
    starts = set(range(0, last + 1, hop_size))
    starts.update((last, last // 2))
    return tuple(sorted(starts))


def pilot_records(
    records: Sequence[AudioRecord], per_class: int, seed: int,
) -> tuple[tuple[AudioRecord, ...], tuple[AudioRecord, ...]]:
    """Make deterministic, speaker-disjoint balanced calibration and comparison subsets."""
    speakers = np.array(sorted({record.speaker_id for record in records}))
    if len(speakers) < 2 or per_class < 1:
        raise ValueError("The pilot needs at least two speakers and a positive class count.")
    rng = np.random.default_rng(seed)
    rng.shuffle(speakers)

    def sample(group: np.ndarray) -> tuple[AudioRecord, ...]:
        selected_speakers = set(group)
        indices = []
        for label in (0, 1):
            available = [
                i for i, record in enumerate(records)
                if record.speaker_id in selected_speakers and record.label == label
            ]
            if len(available) < per_class:
                raise ValueError(f"Only {len(available)} label {label} trials available for this speaker group.")
            indices.extend(rng.choice(available, per_class, replace=False).tolist())
        return tuple(records[i] for i in sorted(indices))

    midpoint = len(speakers) // 2
    return sample(speakers[:midpoint]), sample(speakers[midpoint:])


def score_methods(
    records: Sequence[AudioRecord], config: dict[str, Any],
    models: dict[str, ForensicAudioCNN], condition: str, device: torch.device,
) -> tuple[np.ndarray, dict[str, dict[str, np.ndarray]], int]:
    """Score both methods on the same utterances, reusing the original center window."""
    preprocessor = WaveformPreprocessor.from_config(config)
    if preprocessor.crop != "center":
        raise ValueError("The centered-window comparison requires audio.crop: center.")
    extractor = FeatureExtractor.from_config(config)
    window_size = preprocessor.num_samples
    batch_size = config["evaluation"]["batch_size"]
    hop_size = window_size // 2
    counts = 0
    outputs: dict[str, dict[str, list[float]]] = {
        key: {"center": [], "multi": []} for key in models
    }
    with torch.inference_mode():
        for offset in range(0, len(records), 24):
            features = []
            ranges = []
            for record in records[offset:offset + 24]:
                wave = load_audio(record.path, preprocessor.sample_rate)
                starts = window_starts(len(wave), window_size, hop_size)
                center = max(0, len(wave) - window_size) // 2
                first = len(features)
                for start in starts:
                    # Preserve the historical center score and seed the additional windows independently.
                    trial = record.utterance_id if start == center else f"{record.utterance_id}:{start}"
                    prepared = preprocessor(
                        wave[start:start + window_size], condition=condition,
                        rng=utterance_rng(config["seed"], trial),
                    )
                    features.append(torch.from_numpy(extractor(prepared)))
                ranges.append((first, len(features), first + starts.index(center)))
                counts += len(starts) > 1
            tensor = torch.stack(features)
            for key, model in models.items():
                scores = torch.cat([
                    model(batch.to(device)).float().cpu().reshape(-1)
                    for batch in tensor.split(batch_size)
                ]).numpy()
                for first, last, center in ranges:
                    outputs[key]["center"].append(float(scores[center]))
                    outputs[key]["multi"].append(float(scores[first:last].mean()))
            complete = min(offset + 24, len(records))
            if complete // 400 != offset // 400 or complete == len(records):
                print(f"{condition}: {complete:,}/{len(records):,} utterances scored", flush=True)
    labels = np.array([record.label for record in records])
    return labels, {
        key: {method: np.array(values) for method, values in methods.items()}
        for key, methods in outputs.items()
    }, counts


def load_models_and_metadata(
    config: dict[str, Any], device: torch.device,
) -> tuple[dict[str, ForensicAudioCNN], dict[str, Any]]:
    """Load the frozen CNNs and identify the scoring configuration and exact checkpoints."""
    models = {}
    hashes = {}
    for key, mode in (("model_a", "clean"), ("model_b", "augmented")):
        path = config["paths"][f"{key}_checkpoint"]
        hashes[key] = file_sha256(path)
        model, metadata = load_cnn_checkpoint(path, device)
        if file_sha256(path) != hashes[key]:
            raise ValueError(f"Checkpoint changed while loading {key}.")
        if metadata["mode"] != mode or any(
            metadata["config"][section] != config[section] for section in ("audio", "features", "degradations", "seed")
        ):
            raise ValueError(f"Checkpoint configuration mismatch for {key}.")
        models[key] = model
    identity = {
        "checkpoint_sha256": hashes,
        "score_config": {key: config[key] for key in ("audio", "features", "degradations", "seed")},
    }
    return models, identity


def comparison_metrics(
    labels: np.ndarray, scores: dict[str, dict[str, np.ndarray]],
    clean_calibration: dict, channel_calibration: dict, multi_count: int,
) -> dict[str, Any]:
    """Summarize each scoring method at the fixed clean and known-channel thresholds."""
    def channel_metrics(key: str, method: str, values: np.ndarray) -> dict[str, float]:
        metrics = summarize_scores(labels, values, channel_calibration[key][method]["threshold"])
        for field, replacement in (
            ("threshold_clean", "threshold_operating"),
            ("far_at_clean", "far_at_operating"),
            ("miss_at_clean", "miss_at_operating"),
        ):
            metrics[replacement] = metrics.pop(field)
        return metrics

    return {
        "multi_window_trials": multi_count,
        "models": {
            key: {
                method: summarize_scores(labels, values, clean_calibration[key][method]["threshold"])
                for method, values in methods.items()
            }
            for key, methods in scores.items()
        },
        "models_at_channel_threshold": {
            key: {
                method: channel_metrics(key, method, values)
                for method, values in methods.items()
            }
            for key, methods in scores.items()
        },
    }


def paired_ber_improvement(
    records: Sequence[AudioRecord], labels: np.ndarray, scores: np.ndarray,
    clean_threshold: float, channel_threshold: float, seed: int, replicates: int,
    level: float,
) -> dict[str, float | int]:
    """Bootstrap clean-minus-channel balanced error by resampling paired speakers."""
    if replicates < 1 or not 0.0 < level < 1.0:
        raise ValueError("Use positive bootstrap replicates and a confidence level between zero and one.")
    _, speaker_indices = np.unique([record.speaker_id for record in records], return_inverse=True)
    count = int(speaker_indices.max()) + 1
    old_errors = (scores >= clean_threshold) != labels
    new_errors = (scores >= channel_threshold) != labels
    difference = old_errors.astype(float) - new_errors.astype(float)
    totals = np.array([np.bincount(speaker_indices[labels == label], minlength=count) for label in (0, 1)])
    changes = np.array([
        np.bincount(speaker_indices[labels == label], weights=difference[labels == label], minlength=count)
        for label in (0, 1)
    ])
    point = 100.0 * (changes.sum(axis=1) / totals.sum(axis=1)).mean()
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(replicates):
        weights = np.bincount(rng.integers(0, count, size=count), minlength=count)
        denominator = totals @ weights
        if denominator.min() > 0:
            estimates.append(100.0 * (changes @ weights / denominator).mean())
    if not estimates:
        raise ValueError("No bootstrap resample contained both classes.")
    tail = (1.0 - level) / 2.0
    lower, upper = np.quantile(estimates, [tail, 1.0 - tail])
    return {
        "difference_pp": float(point), "ci_lower_pp": float(lower), "ci_upper_pp": float(upper),
        "confidence_level": level, "valid_replicates": len(estimates),
    }


def run_pilot(config: dict[str, Any], per_class: int, device_name: str) -> dict[str, Any]:
    """Calibrate on one dev speaker group and compare on a separate dev speaker group."""
    seed_everything(config["seed"], config["deterministic"])
    device = resolve_device(device_name)
    records = load_asvspoof_manifests(config["dataset"]["root"], audio_splits=("dev",))["dev"]
    calibration, comparison = pilot_records(records, per_class, config["seed"])
    models, identity = load_models_and_metadata(config, device)

    print(f"Calibration group: {len(calibration):,} utterances; device={device}", flush=True)
    calibration_by_condition = {}
    for condition in ("clean", "full_telephony"):
        labels, scores, _ = score_methods(calibration, config, models, condition, device)
        calibration_by_condition[condition] = {
            key: {
                method: {
                    "threshold": summarize_scores(labels, values)["threshold_clean"],
                    "lr_calibration": fit_lr_calibration(labels, values, config["seed"]),
                }
                for method, values in methods.items()
            }
            for key, methods in scores.items()
        }
    thresholds = calibration_by_condition["clean"]
    results = {
        "scope": "Exploratory speaker-disjoint comparison within the development set",
        **identity,
        "seed": config["seed"],
        "calibration_trials": len(calibration),
        "comparison_trials": len(comparison),
        "calibration_speakers": sorted({record.speaker_id for record in calibration}),
        "comparison_speakers": sorted({record.speaker_id for record in comparison}),
        "calibration": thresholds,
        "telephone_calibration": calibration_by_condition["full_telephony"],
        "conditions": {},
    }
    print(f"Comparison group: {len(comparison):,} utterances", flush=True)
    for condition in ("clean", "full_telephony"):
        labels, scores, multi_count = score_methods(comparison, config, models, condition, device)
        results["conditions"][condition] = comparison_metrics(
            labels, scores, thresholds, calibration_by_condition[condition], multi_count,
        )
    return results


def run_independent_check(
    config: dict[str, Any], subset_manifest: Path, calibration_pilot: Path, device_name: str,
) -> dict[str, Any]:
    """Evaluate fixed development-calibrated methods on an explicit official eval subset."""
    seed_everything(config["seed"], config["deterministic"])
    device = resolve_device(device_name)
    models, identity = load_models_and_metadata(config, device)
    pilot = json.loads(calibration_pilot.read_text(encoding="utf-8"))
    if any(pilot.get(key) != value for key, value in identity.items()):
        raise ValueError("Pilot calibration does not match the current checkpoints and scoring configuration.")
    subset = json.loads(subset_manifest.read_text(encoding="utf-8"))
    ids = subset["utterance_ids"]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("The evaluation subset must contain unique utterances.")
    records = load_asvspoof_manifests(config["dataset"]["root"], audio_splits=("eval",))["eval"]
    official = {record.utterance_id: record for record in records}
    if not set(ids).issubset(official):
        raise ValueError("The subset contains utterances outside the official evaluation protocol.")
    comparison = tuple(official[utterance_id] for utterance_id in ids)
    for record in comparison:
        if not record.path.is_file():
            raise FileNotFoundError(record.path)
    results = {
        "scope": "Independent subset of the official evaluation split",
        **identity,
        "calibration_pilot_sha256": file_sha256(calibration_pilot),
        "subset_manifest_sha256": file_sha256(subset_manifest),
        "trials": len(comparison),
        "genuine": sum(record.label == 0 for record in comparison),
        "spoof": sum(record.label == 1 for record in comparison),
        "speakers": len({record.speaker_id for record in comparison}),
        "conditions": {},
    }
    print(f"Independent evaluation subset: {len(comparison):,} utterances", flush=True)
    for condition in ("clean", "full_telephony"):
        labels, scores, multi_count = score_methods(comparison, config, models, condition, device)
        channel = pilot["calibration"] if condition == "clean" else pilot["telephone_calibration"]
        results["conditions"][condition] = comparison_metrics(
            labels, scores, pilot["calibration"], channel, multi_count,
        )
        if condition == "full_telephony":
            results["threshold_improvement"] = {
                key: paired_ber_improvement(
                    comparison, labels, methods["center"], pilot["calibration"][key]["center"]["threshold"],
                    channel[key]["center"]["threshold"], config["seed"],
                    config["evaluation"]["bootstrap_replicates"], config["evaluation"]["confidence_level"],
                )
                for key, methods in scores.items()
            }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--per-class", type=int, default=800)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, default=Path("results/window_analysis_pilot.json"))
    parser.add_argument("--eval-subset", type=Path, help="Manifest of selected official eval utterance IDs")
    parser.add_argument("--calibration-pilot", type=Path, help="Development pilot JSON with both calibrations")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.eval_subset:
        if args.calibration_pilot is None:
            parser.error("--eval-subset requires --calibration-pilot")
        results = run_independent_check(config, args.eval_subset, args.calibration_pilot, args.device)
    else:
        results = run_pilot(config, args.per_class, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Window analysis results: {args.output}", flush=True)


if __name__ == "__main__":
    main()
