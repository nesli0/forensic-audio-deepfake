"""Official ASVspoof 2019 LA manifests and the shared PyTorch audio dataset."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence, TypedDict

import numpy as np
import torch
from torch.utils.data import Dataset

from .features import FeatureExtractor, WaveformPreprocessor, load_audio

OfficialSplit = Literal["train", "dev", "eval"]
PROTOCOLS: dict[OfficialSplit, str] = {
    "train": "ASVspoof2019.LA.cm.train.trn.txt",
    "dev": "ASVspoof2019.LA.cm.dev.trl.txt",
    "eval": "ASVspoof2019.LA.cm.eval.trl.txt",
}
LABELS = {"bonafide": 0, "spoof": 1}
CUSTOM_EXTENSIONS = {".wav", ".mp3", ".m4a"}


@dataclass(frozen=True)
class AudioRecord:
    """A labeled utterance and its source partition."""

    utterance_id: str
    speaker_id: str
    attack_id: str
    path: Path
    label: int
    split: OfficialSplit | Literal["custom_phone"]


def _read_protocol(path: Path, audio_dir: Path, split: OfficialSplit) -> tuple[AudioRecord, ...]:
    records = []
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8-sig") as protocol:
        for line_number, line in enumerate(protocol, 1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) != 5:
                raise ValueError(f"{path}:{line_number}: expected five CM protocol columns.")
            speaker_id, utterance_id, _, attack_id, label = fields
            if label not in LABELS:
                raise ValueError(f"{path}:{line_number}: expected a labeled bonafide or spoof trial, got {label!r}.")
            if not re.fullmatch(r"[A-Za-z0-9_-]+", utterance_id) or speaker_id == "-":
                raise ValueError(f"{path}:{line_number}: invalid utterance ID or missing speaker ID.")
            if utterance_id in seen_ids:
                raise ValueError(f"{path}:{line_number}: duplicate utterance {utterance_id!r}.")
            seen_ids.add(utterance_id)
            audio_path = audio_dir / f"{utterance_id}.flac"
            records.append(AudioRecord(utterance_id, speaker_id, attack_id, audio_path, LABELS[label], split))
    if not records:
        raise ValueError(f"The {split} protocol is empty: {path}")
    return tuple(records)


def load_asvspoof_manifests(
    root: str | Path, *, audio_splits: tuple[OfficialSplit, ...] = ("train", "dev", "eval"),
) -> dict[OfficialSplit, tuple[AudioRecord, ...]]:
    """Load all official protocols, requiring audio directories for the selected splits."""
    root = Path(root).expanduser().resolve()
    protocol_folder = "ASVspoof2019_LA_cm_protocols"
    candidates = (root, root / "LA", root / "LA" / "LA")
    la_root = next((candidate for candidate in candidates if (candidate / protocol_folder).is_dir()), None)
    if la_root is None:
        raise FileNotFoundError(f"Could not find {protocol_folder} under {root}, LA/, or LA/LA/.")

    manifests = {}
    for split, filename in PROTOCOLS.items():
        protocol_path = la_root / protocol_folder / filename
        audio_dir = la_root / f"ASVspoof2019_LA_{split}" / "flac"
        if not protocol_path.is_file() or (split in audio_splits and not audio_dir.is_dir()):
            raise FileNotFoundError(f"The official {split} split requires {protocol_path} and {audio_dir}.")
        manifests[split] = _read_protocol(protocol_path, audio_dir, split)

    speakers = {split: {record.speaker_id for record in records} for split, records in manifests.items()}
    utterances = {split: {record.utterance_id for record in records} for split, records in manifests.items()}
    for left, right in combinations(manifests, 2):
        shared_speakers = speakers[left] & speakers[right]
        shared_utterances = utterances[left] & utterances[right]
        if shared_speakers or shared_utterances:
            examples = f"speakers={sorted(shared_speakers)[:5]}, utterances={sorted(shared_utterances)[:5]}"
            raise ValueError(f"ASVspoof split leakage between {left} and {right}: {examples}.")
    return manifests


def load_custom_phone_manifest(root: str | Path) -> tuple[AudioRecord, ...]:
    """Map custom real and fake clips to labels, returning an empty tuple for an absent root."""
    root = Path(root).expanduser().resolve()
    if not root.exists():
        return ()

    records = []
    for directory, label in (("real", 0), ("fake", 1)):
        folder = root / directory
        paths = sorted(
            path for path in folder.rglob("*") if path.suffix.lower() in CUSTOM_EXTENSIONS and path.is_file()
        )
        if not paths:
            raise ValueError(f"Expected at least one .wav, .mp3, or .m4a clip in {folder}.")
        for path in paths:
            clip_id = path.relative_to(root).as_posix()
            records.append(AudioRecord(clip_id, "", "", path, label, "custom_phone"))
    return tuple(records)


def bce_pos_weight(records: Sequence[AudioRecord]) -> float:
    """Return genuine-count/spoof-count for BCEWithLogitsLoss with spoof as label 1."""
    counts = Counter(record.label for record in records)
    if not counts[0] or not counts[1]:
        raise ValueError("Computing a positive-class weight requires both classes.")
    return counts[0] / counts[1]


def select_training_records(
    records: Sequence[AudioRecord],
    *,
    balanced: bool = False,
    max_per_class: int | None = None,
    seed: int = 2026,
) -> tuple[AudioRecord, ...]:
    """Optionally subsample official training records without replacement or split changes."""
    if any(record.split != "train" for record in records):
        raise ValueError("Only official training records may be used for training or balanced subsampling.")
    if not balanced:
        return tuple(records)
    if max_per_class is not None and max_per_class < 1:
        raise ValueError("The balanced subset cap must be positive or null.")

    genuine = [index for index, record in enumerate(records) if record.label == 0]
    spoof = [index for index, record in enumerate(records) if record.label == 1]
    per_class = min(len(genuine), len(spoof))
    if not per_class:
        raise ValueError("Balanced subsampling requires both training classes.")
    if max_per_class is not None:
        per_class = min(per_class, max_per_class)

    rng = np.random.default_rng(seed)
    selected_genuine = rng.choice(genuine, per_class, replace=False)
    selected_spoof = rng.choice(spoof, per_class, replace=False)
    selected = np.concatenate((selected_genuine, selected_spoof))
    return tuple(records[index] for index in sorted(selected))


def utterance_rng(seed: int, utterance_id: str, epoch: int = 0) -> np.random.Generator:
    """Derive a stable per-utterance RNG independent of process and DataLoader worker order."""
    digest = hashlib.blake2b(f"{seed}:{epoch}:{utterance_id}".encode("utf-8"), digest_size=16).digest()
    return np.random.default_rng(int.from_bytes(digest, "little"))


class _AudioSample(TypedDict):
    label: int
    utterance_id: str
    speaker_id: str


class AudioSample(_AudioSample, total=False):
    """An example with waveforms, CNN features, or both for default DataLoader collation."""

    waveform: torch.Tensor
    features: torch.Tensor


class AudioDataset(Dataset[AudioSample]):
    """Decode and process official or custom manifest records on demand."""

    def __init__(
        self,
        records: Sequence[AudioRecord],
        preprocessor: WaveformPreprocessor,
        *,
        condition: str = "clean",
        feature_extractor: FeatureExtractor | None = None,
        include_waveform: bool = True,
        seed: int = 2026,
    ) -> None:
        if condition == "augmented" and any(record.split != "train" for record in records):
            raise ValueError("Random channel augmentation is only available for the official training split.")
        if not include_waveform and feature_extractor is None:
            raise ValueError("The dataset must return waveforms, features, or both.")
        self.records = tuple(records)
        self.preprocessor = preprocessor
        self.condition = condition
        self.feature_extractor = feature_extractor
        self.include_waveform = include_waveform
        self.seed = seed
        self.epoch = 0

    @classmethod
    def from_config(
        cls,
        records: Sequence[AudioRecord],
        config: Mapping[str, Any],
        *,
        condition: str = "clean",
        include_features: bool = True,
        include_waveform: bool = True,
    ) -> AudioDataset:
        """Create a dataset using the same waveform and feature settings across models."""
        return cls(
            records,
            WaveformPreprocessor.from_config(config),
            condition=condition,
            feature_extractor=FeatureExtractor.from_config(config) if include_features else None,
            include_waveform=include_waveform,
            seed=config["seed"],
        )

    def set_epoch(self, epoch: int) -> None:
        """Set the training RNG epoch before iterating a loader with non-persistent workers."""
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> AudioSample:
        record = self.records[index]
        waveform = load_audio(record.path, self.preprocessor.sample_rate)
        epoch = self.epoch if record.split == "train" else 0
        rng = utterance_rng(self.seed, record.utterance_id, epoch)
        waveform = self.preprocessor(waveform, condition=self.condition, rng=rng)
        sample: AudioSample = {
            "label": record.label,
            "utterance_id": record.utterance_id,
            "speaker_id": record.speaker_id,
        }
        if self.include_waveform:
            sample["waveform"] = torch.from_numpy(waveform)
        if self.feature_extractor is not None:
            sample["features"] = torch.from_numpy(self.feature_extractor(waveform))
        return sample
