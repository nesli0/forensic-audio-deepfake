"""Train the clean, telephone-augmented, or RawBoost CNN on ASVspoof 2019 LA."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import sys
from collections import Counter
from collections.abc import Sequence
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
from torch.optim.lr_scheduler import StepLR
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, WeightedRandomSampler

from .dataset import (
    TRAIN_SPLITS,
    AudioDataset,
    AudioRecord,
    bce_pos_weight,
    load_asvspoof_manifests,
    load_in_the_wild_manifest,
    load_mlaad_manifest,
    mixed_dev_records,
    select_training_records,
    split_in_the_wild,
    split_mlaad,
)
from .features import DEFAULT_CONFIG, load_config
from .models import MODEL_MODES, build_model, resolve_device

MODE_TO_MODEL: dict[str, str] = {mode: key for key, mode in MODEL_MODES.items()}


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


def mixed_training_sampler(
    records: Sequence[AudioRecord],
    num_samples: int,
    seed: int,
) -> WeightedRandomSampler:
    """Draw each (source x class) cell with equal total probability (4 cells or 6 with MLAAD)."""
    if num_samples < 1:
        raise ValueError("num_samples must be positive.")
    present_splits = {record.split for record in records}
    unknown_splits = present_splits - TRAIN_SPLITS
    if unknown_splits:
        raise ValueError(f"Unexpected training splits for mixed training: {sorted(unknown_splits)}.")
    expected_splits = ("train", "itw_train", "mlaad_train") if "mlaad_train" in present_splits else ("train", "itw_train")
    cells = tuple((split, label) for split in expected_splits for label in (0, 1))
    counts = Counter((record.split, record.label) for record in records)
    unknown = set(counts) - set(cells)
    if unknown:
        raise ValueError(f"Unexpected (split, label) cells for mixed training: {sorted(unknown)}.")
    missing = [cell for cell in cells if counts[cell] == 0]
    if missing:
        raise ValueError(f"Mixed training requires all {len(cells)} (source, class) cells; missing {missing}.")
    weights = torch.tensor(
        [1.0 / (len(cells) * counts[(record.split, record.label)]) for record in records],
        dtype=torch.double,
    )
    return WeightedRandomSampler(
        weights=weights,
        num_samples=num_samples,
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )


def _ema_multi_avg_fn(decay: float):
    """Wrap PyTorch's EMA multi-avg function so integer buffers copy cleanly."""
    base_fn = get_ema_multi_avg_fn(decay)

    @torch.no_grad()
    def update(
        averaged_params: list[torch.Tensor],
        current_params: list[torch.Tensor],
        num_averaged: torch.Tensor | int,
    ) -> None:
        float_avg: list[torch.Tensor] = []
        float_cur: list[torch.Tensor] = []
        for avg, cur in zip(averaged_params, current_params):
            if avg.is_floating_point() or avg.is_complex():
                float_avg.append(avg)
                float_cur.append(cur)
            else:
                avg.copy_(cur)
        if float_avg:
            base_fn(float_avg, float_cur, num_averaged)

    return update


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.BCEWithLogitsLoss,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    optimizer: torch.optim.Optimizer | None = None,
    ema_model: AveragedModel | None = None,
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
                scale_before = scaler.get_scale() if scaler.is_enabled() else None
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                stepped = not scaler.is_enabled() or scaler.get_scale() >= scale_before
                if ema_model is not None and stepped:
                    ema_model.update_parameters(model)
            total_loss += loss.detach() * len(target)
            labels.append(batch["label"])
            scores.append(logits.detach().float().cpu())
            if batch_index == 1 or batch_index % report_every == 0 or batch_index == total_batches:
                logging.info("%s: %d/%d batches complete", stage, batch_index, total_batches)
    all_labels = torch.cat(labels).numpy()
    metrics = binary_metrics(all_labels, torch.cat(scores).numpy())
    return {"loss": float(total_loss.item() / len(all_labels)), **metrics}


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
    if mode not in MODE_TO_MODEL:
        raise ValueError(f"Training mode must be one of {', '.join(MODE_TO_MODEL)}.")
    settings = config["training"]
    if settings["epochs"] < 1:
        raise ValueError("Training requires at least one epoch.")
    lr_halve_every = settings.get("lr_halve_every")
    if lr_halve_every is not None and (
        isinstance(lr_halve_every, bool) or not isinstance(lr_halve_every, int) or lr_halve_every < 1
    ):
        raise ValueError("training.lr_halve_every must be a positive integer or null.")
    ema_decay = settings.get("ema_decay")
    if ema_decay is not None and (
        isinstance(ema_decay, bool)
        or not isinstance(ema_decay, (int, float))
        or not 0.0 < float(ema_decay) < 1.0
    ):
        raise ValueError("training.ema_decay must be null or strictly between 0 and 1.")
    selection_start_raw = settings.get("selection_start_epoch", 1)
    selection_start = 1 if selection_start_raw is None else selection_start_raw
    if isinstance(selection_start, bool) or not isinstance(selection_start, int) or selection_start < 1:
        raise ValueError("training.selection_start_epoch must be a positive integer or null.")
    effective_selection_start = min(selection_start, settings["epochs"])
    seed = config["seed"]
    seed_everything(seed, config["deterministic"])
    device = resolve_device(settings["device"])
    manifests = load_asvspoof_manifests(config["dataset"]["root"])
    asv_records = select_training_records(
        manifests["train"], balanced=config["dataset"]["balanced_train"],
        max_per_class=config["dataset"]["max_per_class"], seed=seed,
    )
    in_the_wild_training = bool(config["dataset"].get("in_the_wild_training", False))
    mlaad_training = bool(config["dataset"].get("mlaad_training", False))
    if mlaad_training and not in_the_wild_training:
        raise ValueError("dataset.mlaad_training requires dataset.in_the_wild_training to be true.")
    train_sampler: WeightedRandomSampler | None = None
    if in_the_wild_training:
        itw_root = config["dataset"].get("in_the_wild_root")
        if not itw_root:
            raise FileNotFoundError(
                "dataset.in_the_wild_training is true, but dataset.in_the_wild_root is not configured."
            )
        itw_all = load_in_the_wild_manifest(itw_root)
        if not itw_all:
            raise FileNotFoundError(
                f"dataset.in_the_wild_training is true, but In-the-Wild folder was not found: "
                f"{Path(itw_root).expanduser().resolve()}"
            )
        itw_splits = split_in_the_wild(itw_all, seed)
        speaker_counts = {
            part: len({record.speaker_id for record in part_records})
            for part, part_records in itw_splits.items()
        }
        itw_train = itw_splits["train"]
        itw_dev = itw_splits["dev"]
        del itw_splits
        records = (*asv_records, *itw_train)
        dev_records = mixed_dev_records(manifests["dev"], itw_dev, seed)
        if mlaad_training:
            mlaad_root = config["dataset"].get("mlaad_root")
            if not mlaad_root:
                raise FileNotFoundError(
                    "dataset.mlaad_training is true, but dataset.mlaad_root is not configured."
                )
            mlaad_all = load_mlaad_manifest(mlaad_root)
            if not mlaad_all:
                raise FileNotFoundError(
                    f"dataset.mlaad_training is true, but MLAAD folder was not found: "
                    f"{Path(mlaad_root).expanduser().resolve()}"
                )
            mlaad_drop_heldout = bool(config["dataset"].get("mlaad_drop_heldout_narrators", False))
            mlaad_splits = split_mlaad(mlaad_all, seed, drop_heldout_narrators=mlaad_drop_heldout)
            mlaad_tools = {
                part: sorted({record.attack_id for record in part_records if record.label == 1})
                for part, part_records in mlaad_splits.items()
            }
            mlaad_train = mlaad_splits["train"]
            mlaad_dev = mlaad_splits["dev"]
            del mlaad_splits
            records = (*records, *mlaad_train)
            dev_records = (*dev_records, *mlaad_dev)
            cell_counts = Counter((record.split, record.label) for record in records)
            logging.info(
                "Mixed training cell counts: asvspoof_bonafide=%d asvspoof_spoof=%d "
                "itw_bonafide=%d itw_spoof=%d mlaad_bonafide=%d mlaad_spoof=%d",
                cell_counts[("train", 0)],
                cell_counts[("train", 1)],
                cell_counts[("itw_train", 0)],
                cell_counts[("itw_train", 1)],
                cell_counts[("mlaad_train", 0)],
                cell_counts[("mlaad_train", 1)],
            )
            logging.info(
                "In-the-Wild speaker counts: train=%d dev=%d test=%d",
                speaker_counts["train"],
                speaker_counts["dev"],
                speaker_counts["test"],
            )
            for part in ("train", "dev", "test", "test_de"):
                logging.info(
                    "MLAAD %s tools (%d): %s",
                    part,
                    len(mlaad_tools[part]),
                    ", ".join(mlaad_tools[part]),
                )
        else:
            cell_counts = Counter((record.split, record.label) for record in records)
            logging.info(
                "Mixed training cell counts: asvspoof_bonafide=%d asvspoof_spoof=%d itw_bonafide=%d itw_spoof=%d",
                cell_counts[("train", 0)],
                cell_counts[("train", 1)],
                cell_counts[("itw_train", 0)],
                cell_counts[("itw_train", 1)],
            )
            logging.info(
                "In-the-Wild speaker counts: train=%d dev=%d test=%d",
                speaker_counts["train"],
                speaker_counts["dev"],
                speaker_counts["test"],
            )
        train_sampler = mixed_training_sampler(records, num_samples=len(asv_records), seed=seed)
        pos_weight: torch.Tensor | None = torch.tensor(1.0, device=device)
    else:
        records = asv_records
        dev_records = manifests["dev"]
        weight = bce_pos_weight(records)
        pos_weight = torch.tensor(weight, device=device) if settings["use_pos_weight"] else None

    train_data = AudioDataset.from_config(records, config, condition=mode, include_waveform=False)
    dev_data = AudioDataset.from_config(dev_records, config, include_waveform=False)
    loader_settings = {
        "batch_size": settings["batch_size"], "num_workers": settings["num_workers"],
        "pin_memory": device.type == "cuda", "worker_init_fn": _seed_worker,
    }
    if train_sampler is not None:
        train_loader = DataLoader(
            train_data, sampler=train_sampler, generator=torch.Generator().manual_seed(seed), **loader_settings
        )
    else:
        train_loader = DataLoader(
            train_data, shuffle=True, generator=torch.Generator().manual_seed(seed), **loader_settings
        )
    dev_loader = DataLoader(dev_data, generator=torch.Generator().manual_seed(seed), **loader_settings)
    model = build_model(config).to(device)
    ema_model = (
        AveragedModel(model, device=device, multi_avg_fn=_ema_multi_avg_fn(float(ema_decay)), use_buffers=True)
        if ema_decay is not None
        else None
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    scheduler = StepLR(optimizer, step_size=lr_halve_every, gamma=0.5) if lr_halve_every is not None else None
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    model_key = MODE_TO_MODEL[mode]
    checkpoint_path = Path(config["paths"][f"{model_key}_checkpoint"])
    history_path = Path(config["paths"][f"{model_key}_history"])
    best = (float("inf"), float("inf"))
    history = []
    logging.info("mode=%s device=%s train=%d dev=%d pos_weight=%s", mode, device, len(train_data), len(dev_data), pos_weight)
    for epoch in range(1, settings["epochs"] + 1):
        started = perf_counter()
        train_data.set_epoch(epoch)
        current_lr = float(optimizer.param_groups[0]["lr"])
        logging.info("Epoch %d/%d: training", epoch, settings["epochs"])
        train_metrics = _run_epoch(model, train_loader, criterion, device, scaler, optimizer, ema_model=ema_model)
        logging.info("Epoch %d/%d: validating on clean development audio", epoch, settings["epochs"])
        if epoch == 1:
            dev_loader = _dev_feature_loader(dev_data, dev_loader, config, device)
        eval_model = ema_model.module if ema_model is not None else model
        dev_metrics = _run_epoch(eval_model, dev_loader, criterion, device, scaler)
        entry = {"epoch": epoch, "learning_rate": current_lr, "train": train_metrics, "dev": dev_metrics}
        history.append(entry)
        logging.info("%s", json.dumps(entry))
        logging.info("Epoch %d/%d took %.1f seconds", epoch, settings["epochs"], perf_counter() - started)
        rank = (dev_metrics["eer_percent"], dev_metrics["loss"])
        if epoch >= effective_selection_start and rank < best:
            best = rank
            _save(checkpoint_path, {
                "format_version": 1, "mode": mode, "epoch": epoch,
                "config": config, "dev_metrics": dev_metrics,
                "model_state_dict": eval_model.state_dict(),
            }, checkpoint=True)
        _save(history_path, {"mode": mode, "seed": seed, "epochs": history}, checkpoint=False)
        if scheduler is not None:
            scheduler.step()
    return history


def main() -> None:
    """Parse training arguments and launch a run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=tuple(MODE_TO_MODEL), required=True)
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
