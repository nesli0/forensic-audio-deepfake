"""Evaluate the CNNs and a pretrained baseline on paired channel conditions."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, roc_curve
from torch.utils.data import DataLoader

from .baseline import AASISTBaseline, Wav2Vec2Baseline, load_baseline
from .dataset import AudioDataset, AudioRecord, load_asvspoof_manifests, load_custom_phone_manifest, utterance_rng
from .features import DEFAULT_CONFIG, FeatureExtractor, WaveformPreprocessor, load_audio, load_config
from .forensic_report import file_sha256
from .models import ForensicAudioCNN, load_cnn_checkpoint, resolve_device
from .train import interpolated_eer, seed_everything

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODEL_NAMES = {"model_a": "Model A", "model_b": "Model B", "baseline": "Baseline"}
MODEL_COLORS = {"model_a": "#C2410C", "model_b": "#047857", "baseline": "#1D4ED8"}
CONDITION_NAMES = {
    "clean": "Clean", "bandpass_8khz": "Bandpass / 8 kHz", "mulaw": "μ-law",
    "noise_10db": "Noise", "short_2s": "Short clip", "full_telephony": "Full telephony",
    "custom_phone": "Custom phone",
}
FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def _score_arrays(labels: ArrayLike, scores: ArrayLike) -> tuple[IntArray, FloatArray]:
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.ndim != 1 or labels.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per trial.")
    if not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("Metrics and calibration require both bona fide and spoof trials.")
    return labels.astype(np.int64), scores


def error_rates(labels: ArrayLike, scores: ArrayLike, threshold: float) -> tuple[float, float]:
    """Return genuine false alarms and spoof misses as fractions at a fixed threshold."""
    labels, scores = _score_arrays(labels, scores)
    return float(np.mean(scores[labels == 0] >= threshold)), float(np.mean(scores[labels == 1] < threshold))


def summarize_scores(labels: ArrayLike, scores: ArrayLike, clean_threshold: float | None = None) -> dict[str, float]:
    """Report interpolated EER and rates at attainable clean and condition thresholds."""
    labels, scores = _score_arrays(labels, scores)
    far, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    miss = 1.0 - tpr
    # Prefer the most conservative operating point when the errors are equally close.
    index = int(np.argmin(np.abs(far - miss)))
    condition_threshold = float(thresholds[index])
    if not np.isfinite(condition_threshold):
        condition_threshold = float(np.nextafter(scores.max(), np.inf))
    threshold = condition_threshold if clean_threshold is None else clean_threshold
    fixed_far, fixed_miss = error_rates(labels, scores, threshold)
    return {
        "eer_percent": 100.0 * interpolated_eer(far, miss), "roc_auc": float(auc(far, tpr)),
        "threshold_clean": threshold, "far_at_clean": fixed_far, "miss_at_clean": fixed_miss,
        "threshold_condition_eer": condition_threshold,
        "far_at_condition_eer": float(far[index]), "miss_at_condition_eer": float(miss[index]),
    }


def fit_lr_calibration(labels: ArrayLike, scores: ArrayLike, seed: int) -> dict[str, float]:
    """Fit a logistic calibrator and subtract the clean-dev prior log odds."""
    labels, scores = _score_arrays(labels, scores)
    regression = LogisticRegression(random_state=seed, max_iter=1000)
    regression.fit(scores.reshape(-1, 1), labels)
    prior = float(labels.mean())
    return {
        "slope": float(regression.coef_[0, 0]), "dev_spoof_prior": prior,
        "log_lr_intercept": float(regression.intercept_[0] - np.log(prior / (1.0 - prior))),
    }


def score_records(
    records: Sequence[AudioRecord], config: Mapping[str, Any], condition: str,
    models: Mapping[str, ForensicAudioCNN], baseline: AASISTBaseline | Wav2Vec2Baseline | None,
    device: torch.device,
) -> tuple[IntArray, dict[str, FloatArray]]:
    """Score ordered trials and shared channel realizations for the selected models."""
    workers = config["training"]["num_workers"]
    # WAV and feature tensors share worker memory, so limit outstanding batches.
    batch_size = config["evaluation"]["batch_size"]
    data = AudioDataset.from_config(records, config, condition=condition, include_waveform=baseline is not None)
    loader = DataLoader(data, batch_size=batch_size, num_workers=workers,
                        prefetch_factor=1 if workers else None, pin_memory=device.type == "cuda")
    scores: dict[str, list[torch.Tensor]] = {key: [] for key in models}
    if baseline is not None:
        scores["baseline"] = []
    labels = []
    total = len(data)
    scored = 0
    next_report = 1
    with torch.inference_mode():
        for batch in loader:
            labels.append(batch["label"])
            features = batch["features"].to(device, non_blocking=True)
            for key, model in models.items():
                scores[key].append(model(features).float().cpu())
            if baseline is not None:
                waveforms = batch["waveform"]
                for mini_batch in waveforms.split(config["evaluation"].get("baseline_batch_size", 16)):
                    scores["baseline"].append(baseline.score(mini_batch))
            scored += len(batch["label"])
            if scored >= next_report or scored == total:
                print(f"  {scored:,}/{total:,} trials scored", flush=True)
                next_report = (scored // 5000 + 1) * 5000
    trial_labels = torch.cat(labels).numpy().astype(np.int64)
    return trial_labels, {key: torch.cat(values).numpy().astype(np.float64) for key, values in scores.items()}


def calibration_cost(labels: IntArray, scores: FloatArray, calibration: Mapping[str, float]) -> float:
    """Return the class-balanced log likelihood-ratio cost (C_llr)."""
    log_lr = scores * calibration["slope"] + calibration["log_lr_intercept"]
    spoof_cost = np.logaddexp(0.0, -log_lr[labels == 1]).mean()
    bona_cost = np.logaddexp(0.0, log_lr[labels == 0]).mean()
    return float((spoof_cost + bona_cost) / (2.0 * np.log(2.0)))


class _WeightedROC:
    """Pre-sort scores once for paired speaker-weighted ROC calculations."""

    def __init__(self, labels: IntArray, scores: FloatArray) -> None:
        self.order = np.argsort(-scores, kind="stable")
        sorted_scores = scores[self.order]
        self.ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(scores) - 1]
        self.positive = labels[self.order] == 1

    def eer(self, weights: IntArray, bona_count: int, spoof_count: int) -> float:
        weights = weights[self.order]
        tp = np.cumsum(weights * self.positive)[self.ends]
        fp = np.cumsum(weights)[self.ends] - tp
        return 100.0 * interpolated_eer(np.r_[0.0, fp / bona_count], np.r_[1.0, 1.0 - tp / spoof_count])


def test_hypotheses(
    records: Sequence[AudioRecord], labels: IntArray, outputs: Mapping[str, Any],
    threshold: float, *, seed: int, replicates: int, level: float, substantial_pp: float,
) -> dict[str, Any]:
    """Estimate primary effects with paired resampling of speaker clusters."""
    if replicates < 1 or not 0.0 < level < 1.0 or substantial_pp < 0.0:
        raise ValueError("Use positive bootstrap replicates, confidence in (0, 1), and a nonnegative H1 margin.")
    speaker_names, speaker_ids = np.unique([record.speaker_id for record in records], return_inverse=True)
    count = len(speaker_names)
    if count < 2:
        raise ValueError("Speaker-cluster bootstrap requires at least two evaluation speakers.")
    clean_a = outputs["clean"]["model_a"]
    phone_a = outputs["full_telephony"]["model_a"]
    phone_b = outputs["full_telephony"]["model_b"]
    rocs = [_WeightedROC(labels, scores) for scores in (clean_a, phone_a, phone_b)]
    genuine = labels == 0
    shift = (phone_a >= threshold).astype(np.int64) - (clean_a >= threshold).astype(np.int64)

    def contrasts(weights: IntArray) -> tuple[float, float, float] | None:
        bona_count = int(weights[genuine].sum())
        spoof_count = int(weights[~genuine].sum())
        if not bona_count or not spoof_count:
            return None
        clean, phone, augmented = (roc.eer(weights, bona_count, spoof_count) for roc in rocs)
        far_shift = 100.0 * float(np.sum(weights[genuine] * shift[genuine]) / bona_count)
        return phone - clean, phone - augmented, far_shift

    point = contrasts(np.ones(len(labels), dtype=np.int64))
    if point is None:
        raise ValueError("Both classes are required on the evaluation split.")
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(replicates):
        indices = rng.integers(0, count, size=count)
        result = contrasts(np.bincount(indices, minlength=count)[speaker_ids])
        if result is not None:
            samples.append(result)
    if not samples:
        raise ValueError("No paired bootstrap samples contained both classes.")
    bounds = np.quantile(samples, [(1.0 - level) / 2.0, (1.0 + level) / 2.0], axis=0)
    definitions = (
        ("Model A EER: full telephony minus clean", substantial_pp),
        ("Full telephony EER: Model A minus Model B", 0.0),
        ("Model A FAR at its clean threshold: full telephony minus clean", 0.0),
    )
    effects = {}
    for idx, (description, minimum) in enumerate(definitions):
        lower, upper = map(float, bounds[:, idx])
        effects[f"H{idx + 1}"] = {
            "contrast": description, "difference_pp": point[idx], "ci_lower_pp": lower,
            "ci_upper_pp": upper, "minimum_effect_pp": minimum, "supported": lower > minimum,
        }
    return {"confidence_level": level, "speakers": count, "requested_replicates": replicates,
            "valid_replicates": len(samples), "effects": effects}


def _save_figure(fig: plt.Figure, directory: Path, name: str) -> None:
    fig.savefig(directory / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_figures(
    directory: Path, outputs: Mapping[str, Any], labels: Mapping[str, IntArray],
    rows: Sequence[Mapping[str, Any]], first_trial: AudioRecord, config: Mapping[str, Any],
) -> None:
    """Render the five paper-ready figures to the results directory."""
    directory.mkdir(parents=True, exist_ok=True)
    lookup = {(row["condition"], row["model"]): row for row in rows}
    conditions = list(outputs)
    ticks = np.arange(len(conditions))
    names = [CONDITION_NAMES.get(condition, condition) for condition in conditions]
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True, layout="constrained")
        for axis, condition in zip(axes, ("clean", "full_telephony")):
            axis.plot([0, 1], [0, 1], ":", color="0.65")
            for key, name in MODEL_NAMES.items():
                far, tpr, _ = roc_curve(labels[condition], outputs[condition][key])
                curve_auc = lookup[condition, key]["roc_auc"]
                axis.plot(far, tpr, color=MODEL_COLORS[key], label=f"{name} ({curve_auc:.3f})")
            axis.set(title=CONDITION_NAMES[condition], xlabel="False positive rate", aspect="equal")
            axis.legend(loc="lower right", title="ROC-AUC")
        axes[0].set_ylabel("True positive rate")
        _save_figure(fig, directory, "roc_clean_vs_telephony")

        fig, axis = plt.subplots(figsize=(11, 4), layout="constrained")
        for index, (key, name) in enumerate(MODEL_NAMES.items()):
            values = [lookup[condition, key]["eer_percent"] for condition in conditions]
            axis.bar(ticks + (index - 1) * 0.25, values, width=0.24, color=MODEL_COLORS[key], label=name)
        axis.set_xticks(ticks, names, rotation=20, ha="right")
        axis.set(ylabel="Equal error rate (%)")
        axis.legend()
        _save_figure(fig, directory, "eer_by_condition")

        fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
        for axis, (metric, title) in zip(axes, (("far_at_clean", "False alarm rate"), ("miss_at_clean", "Miss rate"))):
            for key, name in MODEL_NAMES.items():
                values = [100.0 * lookup[condition, key][metric] for condition in conditions]
                axis.plot(ticks, values, "o-", color=MODEL_COLORS[key], label=name)
            axis.set(title=title, ylabel="Rate at clean threshold (%)", ylim=(-2, 102))
            axis.set_xticks(ticks, names, rotation=35, ha="right")
        axes[0].legend()
        _save_figure(fig, directory, "fixed_threshold_error_rates")

        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        condition = "full_telephony"
        for axis, key in zip(axes, ("model_a", "model_b")):
            scores = outputs[condition][key]
            edges = np.histogram_bin_edges(scores, bins=40)
            for label, name, color in ((0, "Bona fide", "#0369A1"), (1, "Spoof", "#B45309")):
                axis.hist(scores[labels[condition] == label], density=True, bins=edges,
                          alpha=0.55, label=name, color=color)
            axis.axvline(lookup[condition, key]["threshold_clean"], color="0.2", linestyle="--", label="Clean threshold")
            axis.set(title=MODEL_NAMES[key], xlabel="Raw spoof score", ylabel="Density")
            axis.legend()
        _save_figure(fig, directory, "telephony_score_distributions")

        preprocessor = WaveformPreprocessor.from_config(config)
        extractor = FeatureExtractor.from_config(config)
        source = load_audio(first_trial.path, preprocessor.sample_rate)
        spectra = []
        for condition in ("clean", "full_telephony"):
            rng = utterance_rng(config["seed"], first_trial.utterance_id)
            waveform = preprocessor(source, condition=condition, rng=rng)
            spectra.append(10.0 * np.log10(np.maximum(extractor.power_spectrogram(waveform), 1e-10)))
        maximum = max(float(power.max()) for power in spectra)
        hop_seconds = extractor.hop_length / preprocessor.sample_rate
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
        for axis, power, condition in zip(axes, spectra, ("clean", "full_telephony")):
            plotted = axis.imshow(
                power, origin="lower", aspect="auto", cmap="magma", vmin=maximum - 75.0, vmax=maximum,
                extent=(0.0, power.shape[1] * hop_seconds, 0.0, preprocessor.sample_rate / 2000.0),
            )
            axis.set(title=CONDITION_NAMES[condition], xlabel="Time (s)")
        axes[0].set_ylabel("Frequency (kHz)")
        fig.colorbar(plotted, ax=axes, label="STFT power (dB)")
        _save_figure(fig, directory, "spectrogram_clean_vs_telephony")


def evaluate(
    config: dict[str, Any], backend: str, device_name: str = "auto", *, calibration_only: bool = False,
) -> dict[str, Any]:
    """Fit clean-dev operating points, evaluate held-out trials, and export artifacts."""
    seed_everything(config["seed"], config["deterministic"])
    device = resolve_device(device_name)
    conditions = config["evaluation"]["conditions"]
    required = {"clean", "bandpass_8khz", "mulaw", "noise_10db", "short_2s", "full_telephony"}
    if len(conditions) != len(required) or set(conditions) != required:
        raise ValueError("Evaluation conditions must contain each of the six ASVspoof channel conditions once.")
    audio_splits = ("dev",) if calibration_only else ("train", "dev", "eval")
    manifests = load_asvspoof_manifests(config["dataset"]["root"], audio_splits=audio_splits)
    models = {}
    metadata = {}
    for key, mode in (("model_a", "clean"), ("model_b", "augmented")):
        path = config["paths"][f"{key}_checkpoint"]
        checkpoint_hash = file_sha256(path)
        model, checkpoint = load_cnn_checkpoint(path, device)
        if file_sha256(path) != checkpoint_hash:
            raise ValueError(f"{path} changed while it was being loaded. Finish training before evaluating.")
        if checkpoint["mode"] != mode:
            raise ValueError(f"{path} is not the {mode} checkpoint for {key}.")
        for section in ("audio", "features", "degradations"):
            if checkpoint["config"][section] != config[section]:
                raise ValueError(f"The evaluation {section} settings differ from {key}'s checkpoint.")
        if checkpoint["config"]["seed"] != config["seed"]:
            raise ValueError(f"The evaluation seed differs from {key}'s checkpoint.")
        models[key] = model
        metadata[key] = {"name": MODEL_NAMES[key], "checkpoint_sha256": checkpoint_hash,
                         "checkpoint_version": f"format {checkpoint['format_version']}, epoch {checkpoint['epoch']}"}

    baseline = None
    if not calibration_only:
        baseline = load_baseline(config, backend, device)
        options = config["baseline"]
        metadata["baseline"] = (
            {"name": "AASIST", "checkpoint_sha256": file_sha256(options["aasist_checkpoint"]),
             "checkpoint_version": Path(options["aasist_checkpoint"]).name}
            if backend == "aasist" else
            {"name": options["wav2vec2_model"], "checkpoint_sha256": None,
             "checkpoint_version": options["wav2vec2_revision"]}
        )
    print(f"Scoring clean development audio for calibration ({len(manifests['dev']):,} trials)", flush=True)
    dev_labels, dev_scores = score_records(manifests["dev"], config, "clean", models, baseline, device)
    calibration = {}
    for key, scores in dev_scores.items():
        stats = summarize_scores(dev_labels, scores)
        lr_calibration = fit_lr_calibration(dev_labels, scores, config["seed"])
        stats["cllr"] = calibration_cost(dev_labels, scores, lr_calibration)
        calibration[key] = {"threshold": stats["threshold_clean"], "dev_metrics": stats, "model": metadata[key],
                            "lr_calibration": lr_calibration}

    directory = Path(config["paths"]["results_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    calibration_payload = {"schema_version": 1, "models": calibration}
    (directory / "calibration.json").write_text(
        json.dumps(calibration_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    print(f"Calibration saved: {directory / 'calibration.json'}", flush=True)
    if calibration_only:
        return calibration_payload

    custom = load_custom_phone_manifest(config["dataset"]["custom_phone_root"])
    trials = [(condition, manifests["eval"]) for condition in conditions]
    if custom:
        trials.append(("custom_phone", custom))
    all_scores, all_labels, rows = {}, {}, []
    for condition, records in trials:
        print(f"Scoring {condition} ({len(records)} trials)", flush=True)
        transform = "clean" if condition == "custom_phone" else condition
        labels, scores = score_records(records, config, transform, models, baseline, device)
        all_scores[condition], all_labels[condition] = scores, labels
        for key, values in scores.items():
            stats = summarize_scores(labels, values, calibration[key]["threshold"])
            stats["cllr"] = calibration_cost(labels, values, calibration[key]["lr_calibration"])
            rows.append({"condition": condition, "model": key, "model_name": metadata[key]["name"],
                         "trials": len(labels), **stats})

    settings = config["evaluation"]
    print(f"Testing hypotheses with {settings['bootstrap_replicates']:,} bootstrap replicates", flush=True)
    hypotheses = test_hypotheses(
        manifests["eval"], all_labels["clean"], all_scores, calibration["model_a"]["threshold"],
        seed=config["seed"], replicates=settings["bootstrap_replicates"],
        level=settings["confidence_level"], substantial_pp=settings["h1_min_eer_increase_pp"],
    )
    print(f"Writing figures and metrics to {directory}", flush=True)
    make_figures(directory / "figures", all_scores, all_labels, rows, manifests["eval"][0], config)
    metrics = {"schema_version": 1, "baseline_backend": backend, "seed": config["seed"],
               "audio": config["audio"], "degradations": config["degradations"],
               "calibration": calibration, "hypotheses": hypotheses, "conditions": rows}
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (directory / "summary_table.csv").open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return metrics


def main() -> None:
    """Run the complete evaluation from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--baseline", choices=("aasist", "wav2vec2"), default="aasist")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--calibration-only", action="store_true", help="Calibrate the two saved CNNs on the clean development split for the Gradio app.")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.dataset_root is not None:
        config["dataset"]["root"] = str(args.dataset_root)
    evaluate(config, args.baseline, args.device, calibration_only=args.calibration_only)


if __name__ == "__main__":
    main()
