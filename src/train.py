"""Train either the clean or the channel-augmented CNN on ASVspoof 2019 LA."""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
from pathlib import Path
from tempfile import NamedTemporaryFile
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
    with torch.set_grad_enabled(training):
        for batch in loader:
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
        train_data.set_epoch(epoch)
        train_metrics = _run_epoch(model, train_loader, criterion, device, scaler, optimizer)
        dev_metrics = _run_epoch(model, dev_loader, criterion, device, scaler)
        entry = {"epoch": epoch, "train": train_metrics, "dev": dev_metrics}
        history.append(entry)
        logging.info("%s", json.dumps(entry))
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
    logging.basicConfig(level=logging.INFO, format="%(message)s")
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
