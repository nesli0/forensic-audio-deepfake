"""Train either the clean or the channel-augmented CNN on ASVspoof 2019 LA."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Any

import numpy as np
import torch
from numpy.typing import ArrayLike
from sklearn.metrics import roc_auc_score, roc_curve
from torch import nn
from torch.utils.data import DataLoader

from .dataset import AudioDataset, bce_pos_weight, load_asvspoof_manifests, select_training_records
from .features import DEFAULT_CONFIG, load_config
from .models import ForensicAudioCNN, resolve_device


class _CachedDevFeatures:
    """Read fixed development features from a memory-mapped array."""

    def __init__(self, features: np.ndarray, dataset: AudioDataset) -> None:
        self.features = features
        self.records = dataset.records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int]:
        return {"features": torch.from_numpy(self.features[index]), "label": self.records[index].label}


def _dev_feature_loader(
    dataset: AudioDataset, source: DataLoader, config: dict[str, Any], device: torch.device,
) -> DataLoader:
    """Build clean development features once and reuse them across epochs and models."""
    cache_dir = config["training"].get("dev_feature_cache_dir")
    if not cache_dir:
        return source

    count = len(dataset)
    logging.info("Checking clean development feature cache for %d trials", count)
    settings = {key: config[key] for key in ("audio", "features", "seed")}
    settings["versions"] = {name: version(name) for name in ("numpy", "scipy", "soundfile")}
    fingerprint = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for name in ("dataset.py", "degradations.py", "features.py"):
        fingerprint.update(Path(__file__).with_name(name).read_bytes())
    for index, record in enumerate(dataset.records, start=1):
        stat = record.path.stat()
        identity = [str(record.path), record.utterance_id, record.label, stat.st_size, stat.st_mtime_ns]
        fingerprint.update(json.dumps(identity).encode())
        if index % 2000 == 0 or index == count:
            logging.info("Checked %d/%d development audio files", index, count)

    path = Path(cache_dir) / f"dev-{fingerprint.hexdigest()[:32]}.npy"
    try:
        features = np.load(path, mmap_mode="c")
    except (OSError, ValueError):
        features = None
    if features is None or features.ndim != 4 or len(features) != count or features.dtype != np.float32:
        features = None
        logging.info("Preparing clean development features in %s", path.parent)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            staging = Path(temporary.name)
        mapped = None
        try:
            offset = 0
            next_report = 2000
            for batch in source:
                values = batch["features"].numpy()
                if mapped is None:
                    mapped = np.lib.format.open_memmap(
                        staging, mode="w+", dtype=np.float32, shape=(count, *values.shape[1:]),
                    )
                mapped[offset : offset + len(values)] = values
                offset += len(values)
                if offset >= next_report or offset == count:
                    logging.info("Prepared features for %d/%d development trials", offset, count)
                    next_report = offset + 2000
            if mapped is None or offset != count:
                raise RuntimeError("Development feature cache did not receive the full split.")
            mapped.flush()
            mapped = None
            try:
                staging.replace(path)
            except PermissionError:
                if not path.is_file():
                    raise
        finally:
            del mapped
            staging.unlink(missing_ok=True)
        features = np.load(path, mmap_mode="c")
    else:
        logging.info("Reusing cached clean development features")
    return DataLoader(
        _CachedDevFeatures(features, dataset), batch_size=source.batch_size,
        pin_memory=device.type == "cuda", generator=source.generator,
    )


def seed_everything(seed: int, deterministic: bool) -> None:
    """Seed the random libraries and configure PyTorch determinism."""
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = not deterministic


def _seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def interpolated_eer(far: np.ndarray, miss: np.ndarray) -> float:
    """Return the equal-error fraction by interpolating between ROC points."""
    difference = far - miss
    upper = int(np.searchsorted(difference, 0.0))
    eer = far[upper]
    if difference[upper] != 0.0:
        lower = upper - 1
        fraction = -difference[lower] / (difference[upper] - difference[lower])
        eer = far[lower] + fraction * (far[upper] - far[lower])
    return float(eer)


def binary_metrics(labels: ArrayLike, scores: ArrayLike) -> dict[str, float]:
    """Return ROC-AUC and linearly interpolated EER (%) for spoof-positive scores."""
    labels = np.asarray(labels)
    if not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("ROC-AUC and EER require both bona fide (0) and spoof (1) trials.")
    far, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    return {"auc": float(roc_auc_score(labels, scores)), "eer_percent": 100 * interpolated_eer(far, 1.0 - tpr)}


def _run_epoch(
    model: ForensicAudioCNN,
    loader: DataLoader,
    criterion: nn.BCEWithLogitsLoss,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    labels, scores = [], []
    total_loss = torch.zeros((), device=device)
    total_batches = len(loader)
    report_every = max(1, (total_batches + 3) // 4)
    stage = "Training" if training else "Validation"
    with torch.set_grad_enabled(training):
        for batch_index, batch in enumerate(loader, start=1):
            target = batch["label"].to(device, dtype=torch.float32, non_blocking=True)
            features = batch["features"].to(device, non_blocking=True)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
                logits = model(features)
                loss = criterion(logits, target)
            if optimizer is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.detach() * len(target)
            labels.append(batch["label"])
            scores.append(logits.detach().float().cpu())
            if batch_index == 1 or batch_index % report_every == 0 or batch_index == total_batches:
                logging.info("%s: %d/%d batches complete", stage, batch_index, total_batches)
    metrics = binary_metrics(torch.cat(labels).numpy(), torch.cat(scores).numpy())
    return {"loss": float(total_loss.item() / len(loader.dataset)), **metrics}


def _save(path: Path, payload: Any, *, checkpoint: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        if checkpoint:
            torch.save(payload, temporary_path)
        else:
            temporary_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def train(config: dict[str, Any], mode: str) -> list[dict[str, Any]]:
    """Train a model and select its checkpoint by clean development EER."""
    if mode not in {"clean", "augmented"}:
        raise ValueError("Training mode must be clean or augmented.")
    settings = config["training"]
    if settings["epochs"] < 1:
        raise ValueError("Training requires at least one epoch.")
    seed = config["seed"]
    seed_everything(seed, config["deterministic"])
    device = resolve_device(settings["device"])
    manifests = load_asvspoof_manifests(config["dataset"]["root"])
    records = select_training_records(
        manifests["train"], balanced=config["dataset"]["balanced_train"],
        max_per_class=config["dataset"]["max_per_class"], seed=seed,
    )
    weight = bce_pos_weight(records)
    train_data = AudioDataset.from_config(records, config, condition=mode, include_waveform=False)
    dev_data = AudioDataset.from_config(manifests["dev"], config, include_waveform=False)
    loader_settings = {
        "batch_size": settings["batch_size"], "num_workers": settings["num_workers"],
        "pin_memory": device.type == "cuda", "worker_init_fn": _seed_worker,
    }
    train_loader = DataLoader(train_data, shuffle=True, generator=torch.Generator().manual_seed(seed), **loader_settings)
    dev_loader = DataLoader(dev_data, generator=torch.Generator().manual_seed(seed), **loader_settings)
    model = ForensicAudioCNN.from_config(config).to(device)
    pos_weight = torch.tensor(weight, device=device) if settings["use_pos_weight"] else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    model_key = "model_a" if mode == "clean" else "model_b"
    checkpoint_path = Path(config["paths"][f"{model_key}_checkpoint"])
    history_path = Path(config["paths"][f"{model_key}_history"])
    best = (float("inf"), float("inf"))
    history = []
    logging.info("mode=%s device=%s train=%d dev=%d pos_weight=%s", mode, device, len(train_data), len(dev_data), pos_weight)
    for epoch in range(1, settings["epochs"] + 1):
        started = perf_counter()
        train_data.set_epoch(epoch)
        logging.info("Epoch %d/%d: training", epoch, settings["epochs"])
        train_metrics = _run_epoch(model, train_loader, criterion, device, scaler, optimizer)
        logging.info("Epoch %d/%d: validating on clean development audio", epoch, settings["epochs"])
        if epoch == 1:
            dev_loader = _dev_feature_loader(dev_data, dev_loader, config, device)
        dev_metrics = _run_epoch(model, dev_loader, criterion, device, scaler)
        entry = {"epoch": epoch, "train": train_metrics, "dev": dev_metrics}
        history.append(entry)
        logging.info("%s", json.dumps(entry))
        logging.info("Epoch %d/%d took %.1f seconds", epoch, settings["epochs"], perf_counter() - started)
        rank = (dev_metrics["eer_percent"], dev_metrics["loss"])
        if rank < best:
            best = rank
            _save(checkpoint_path, {
                "format_version": 1, "mode": mode, "epoch": epoch,
                "config": config, "dev_metrics": dev_metrics,
                "model_state_dict": model.state_dict(),
            }, checkpoint=True)
        _save(history_path, {"mode": mode, "seed": seed, "epochs": history}, checkpoint=False)
    return history


def main() -> None:
    """Parse training arguments and launch a run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("clean", "augmented"), required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--balanced-train", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    config = load_config(args.config)
    if args.dataset_root is not None:
        config["dataset"]["root"] = str(args.dataset_root)
    if args.device is not None:
        config["training"]["device"] = args.device
    if args.balanced_train is not None:
        config["dataset"]["balanced_train"] = args.balanced_train
    train(config, args.mode)


if __name__ == "__main__":
    main()
