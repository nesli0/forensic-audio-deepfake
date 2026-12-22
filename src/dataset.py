"""Official ASVspoof 2019 LA manifests and the shared PyTorch audio dataset."""

from __future__ import annotations

import csv
import hashlib
import logging
import re
from collections import Counter
from dataclasses import dataclass, replace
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
IN_THE_WILD_LABELS = {"bona-fide": 0, "spoof": 1}
CUSTOM_EXTENSIONS = {".wav", ".mp3", ".m4a", ".mp4"}
TRAIN_SPLITS = frozenset({"train", "itw_train", "mlaad_train"})
ITW_SPLIT_RATIOS: dict[str, float] = {"train": 0.4, "dev": 0.1, "test": 0.5}
ITW_MAX_SPEAKER_SHARE = 1 / 3
ITW_PART_SPLITS: dict[str, Literal["itw_train", "itw_dev", "itw_test"]] = {
    "train": "itw_train",
    "dev": "itw_dev",
    "test": "itw_test",
}
MLAAD_LANGUAGES = ("en", "de")
MLAAD_EN_NARRATORS: dict[str, tuple[str, ...]] = {
    "elizabeth_klett": ("jane_eyre", "wives_and_daughters"),
    "mary_ann": ("northandsouth", "midnight_passenger"),
    "elliot_miller": (
        "pink_fairy_book",
        "poisoned_pen",
        "silent_bullet",
        "piratesofersatz",
        "hunters_space",
    ),
    "judy_bieber": (
        "the_sea_fairies",
        "emerald_city_of_oz",
        "skyisland",
        "dorothy_and_wizard_oz",
        "rinkitink_baum",
        "the_master_key",
        "ozma_of_oz",
    ),
}
MLAAD_EN_BOOK_TO_NARRATOR: dict[str, str] = {
    book: narrator
    for narrator, books in MLAAD_EN_NARRATORS.items()
    for book in books
}
MLAAD_NARRATOR_PART: dict[str, Literal["train", "dev", "test"]] = {
    "elizabeth_klett": "train",
    "elliot_miller": "train",
    "mary_ann": "dev",
    "judy_bieber": "test",
}
MLAAD_PART_SPLITS: dict[str, Literal["mlaad_train", "mlaad_dev", "mlaad_test", "mlaad_test_de"]] = {
    "train": "mlaad_train",
    "dev": "mlaad_dev",
    "test": "mlaad_test",
    "test_de": "mlaad_test_de",
}
MLAAD_SPOOF_RATIOS: dict[str, float] = {"train": 0.7, "dev": 0.1, "test": 0.2}
MLAAD_TOOL_FAMILY_PREFIXES: tuple[tuple[str, str], ...] = (
    ("parler", "parler"),
    ("suno_bark", "suno_bark"),
    ("index-tts", "index-tts"),
    ("minimax", "minimax"),
    ("voxcpm", "voxcpm"),
    ("kitten", "kitten"),
    ("nari dia", "nari dia"),
    ("microsoft vibevoice", "microsoft vibevoice"),
    ("llasa", "llasa"),
    ("higgs", "higgs"),
    ("e2-tts", "e2-tts/f5-tts"),
    ("f5-tts", "e2-tts/f5-tts"),
    ("openaudio", "openaudio/fishtts"),
    ("fishtts", "openaudio/fishtts"),
)
_MLAAD_BOOK_PATTERN = re.compile(r"^(.+?)_\d+_.+$")


@dataclass(frozen=True)
class AudioRecord:
    """A labeled utterance and its source partition."""

    utterance_id: str
    speaker_id: str
    attack_id: str
    path: Path
    label: int
    split: OfficialSplit | Literal[
        "custom_phone",
        "in_the_wild",
        "itw_train",
        "itw_dev",
        "itw_test",
        "mlaad",
        "mlaad_train",
        "mlaad_dev",
        "mlaad_test",
        "mlaad_test_de",
    ]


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
    """Map custom real and fake clips to labels, returning an empty tuple for an absent or empty root."""
    root = Path(root).expanduser().resolve()
    if not root.exists():
        return ()
    if not root.is_dir():
        raise ValueError(f"Custom phone root is not a directory: {root}")

    records = []
    for directory, label in (("real", 0), ("fake", 1)):
        folder = root / directory
        if not folder.is_dir():
            continue
        paths = sorted(
            path for path in folder.rglob("*") if path.suffix.lower() in CUSTOM_EXTENSIONS and path.is_file()
        )
        for path in paths:
            clip_id = path.relative_to(root).as_posix()
            records.append(AudioRecord(clip_id, "", "", path, label, "custom_phone"))
    return tuple(records)


def load_in_the_wild_manifest(root: str | Path) -> tuple[AudioRecord, ...]:
    """Load the In-the-Wild meta.csv manifest, returning an empty tuple if root is absent."""
    root = Path(root).expanduser().resolve()
    if not root.exists():
        return ()
    if not root.is_dir():
        raise ValueError(f"In-the-Wild root is not a directory: {root}")

    meta_path = root / "meta.csv"
    if not meta_path.is_file():
        raise FileNotFoundError(f"In-the-Wild metadata file not found: {meta_path}")

    records = []
    seen_ids: set[str] = set()
    with meta_path.open(encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames != ["file", "speaker", "label"]:
            raise ValueError(
                f"{meta_path}: expected header 'file,speaker,label', got {reader.fieldnames!r}."
            )
        for line_number, row in enumerate(reader, start=2):
            filename = (row.get("file") or "").strip()
            speaker_id = (row.get("speaker") or "").strip()
            label_name = (row.get("label") or "").strip()
            if not filename or not filename.lower().endswith(".wav"):
                raise ValueError(f"{meta_path}:{line_number}: expected a .wav filename, got {filename!r}.")
            if not speaker_id:
                raise ValueError(f"{meta_path}:{line_number}: missing speaker ID.")
            if label_name not in IN_THE_WILD_LABELS:
                raise ValueError(
                    f"{meta_path}:{line_number}: expected 'bona-fide' or 'spoof', got {label_name!r}."
                )
            utterance_id = filename[:-4]
            if utterance_id in seen_ids:
                raise ValueError(f"{meta_path}:{line_number}: duplicate utterance {utterance_id!r}.")
            seen_ids.add(utterance_id)
            audio_path = meta_path.parent / filename
            if not audio_path.is_file():
                raise FileNotFoundError(f"{meta_path}:{line_number}: audio file not found: {audio_path}")
            records.append(
                AudioRecord(utterance_id, speaker_id, "-", audio_path, IN_THE_WILD_LABELS[label_name], "in_the_wild")
            )
    if not records:
        raise ValueError(f"The In-the-Wild metadata file is empty: {meta_path}")
    return tuple(records)


def split_in_the_wild(
    records: Sequence[AudioRecord], seed: int
) -> dict[str, tuple[AudioRecord, ...]]:
    """Split In-the-Wild records by speaker into ~40/10/50 train/dev/test parts."""
    if not records:
        raise ValueError("Cannot split an empty In-the-Wild manifest.")

    by_speaker: dict[str, list[AudioRecord]] = {}
    total_counts = [0, 0]
    for record in records:
        if not record.speaker_id:
            raise ValueError("In-the-Wild records require a speaker ID for speaker-disjoint splitting.")
        if record.label not in (0, 1):
            raise ValueError(f"Expected binary label 0 or 1, got {record.label!r}.")
        by_speaker.setdefault(record.speaker_id, []).append(record)
        total_counts[record.label] += 1

    if not total_counts[0] or not total_counts[1]:
        raise ValueError("Splitting In-the-Wild records requires both bona fide and spoof clips.")

    speakers = sorted(by_speaker)
    for speaker in speakers:
        by_speaker[speaker].sort(key=lambda r: (r.utterance_id, str(r.path), r.label))

    rng = np.random.default_rng(seed)
    shuffled_speakers = [speakers[int(index)] for index in rng.permutation(len(speakers))]
    ordered_speakers = sorted(shuffled_speakers, key=lambda spk: len(by_speaker[spk]), reverse=True)

    targets = {
        part: (total_counts[0] * ratio, total_counts[1] * ratio)
        for part, ratio in ITW_SPLIT_RATIOS.items()
    }
    current: dict[str, list[int]] = {part: [0, 0] for part in ITW_SPLIT_RATIOS}
    assigned: dict[str, list[AudioRecord]] = {part: [] for part in ITW_SPLIT_RATIOS}
    tie_order = ("test", "train", "dev")
    typical_size = float(np.median([len(clips) for clips in by_speaker.values()]))

    for speaker in ordered_speakers:
        # One large speaker must not dominate a part, above all the small dev part.
        size = len(by_speaker[speaker])
        eligible = [part for part in tie_order if size <= max(typical_size, sum(targets[part]) * ITW_MAX_SPEAKER_SHARE)]
        best_part = max(
            eligible or tie_order,
            key=lambda part: (
                (targets[part][0] - current[part][0]) / targets[part][0]
                + (targets[part][1] - current[part][1]) / targets[part][1]
            ),
        )
        split_name = ITW_PART_SPLITS[best_part]
        for record in by_speaker[speaker]:
            assigned[best_part].append(replace(record, split=split_name))
            current[best_part][record.label] += 1

    for part in ("train", "dev", "test"):
        if current[part][0] == 0 or current[part][1] == 0:
            raise ValueError(
                f"In-the-Wild speaker split {part!r} lacks a class "
                f"(bona fide: {current[part][0]}, spoof: {current[part][1]})."
            )

    return {
        part: tuple(sorted(assigned[part], key=lambda r: (r.speaker_id, r.utterance_id)))
        for part in ("train", "dev", "test")
    }


def mlaad_tool_family(tool: str) -> str:
    """Return the canonical family key for an MLAAD TTS tool name."""
    lowered = tool.strip().lower()
    for prefix, family in MLAAD_TOOL_FAMILY_PREFIXES:
        if lowered.startswith(prefix):
            return family
    return lowered


def _is_xtts_tool(tool: str) -> bool:
    lowered = tool.lower()
    return "xtts" in lowered or "vixtts" in lowered


def load_mlaad_manifest(root: str | Path) -> tuple[AudioRecord, ...]:
    """Load MLAAD-tiny original and fake WAV clips, returning an empty tuple if root is absent."""
    root = Path(root).expanduser().resolve()
    if not root.exists():
        return ()
    if not root.is_dir():
        raise ValueError(f"MLAAD root is not a directory: {root}")

    records: list[AudioRecord] = []
    for lang in MLAAD_LANGUAGES:
        original_dir = root / "original" / lang
        if original_dir.is_dir():
            wav_paths = sorted(
                (path for path in original_dir.iterdir() if path.is_file() and path.suffix.lower() == ".wav"),
                key=lambda p: p.name,
            )
            for path in wav_paths:
                match = _MLAAD_BOOK_PATTERN.match(path.stem)
                if lang == "en":
                    if match is None:
                        raise ValueError(
                            f"English MLAAD genuine filename does not match '<book>_<digits>_<anything>.wav': "
                            f"{path.name!r}."
                        )
                    book = match.group(1)
                    narrator = MLAAD_EN_BOOK_TO_NARRATOR.get(book)
                    if narrator is None:
                        raise ValueError(
                            f"Unknown English MLAAD book {book!r} in genuine filename {path.name!r}."
                        )
                    speaker_id = f"en:{narrator}"
                else:
                    book = match.group(1) if match is not None else path.stem
                    speaker_id = f"de:{book}"
                utterance_id = path.relative_to(root).as_posix()
                records.append(AudioRecord(utterance_id, speaker_id, "-", path, 0, "mlaad"))

        fake_dir = root / "fake" / lang
        if fake_dir.is_dir():
            tool_dirs = sorted(
                (entry for entry in fake_dir.iterdir() if entry.is_dir()),
                key=lambda p: p.name,
            )
            for tool_dir in tool_dirs:
                tool = tool_dir.name
                speaker_id = f"{lang}:{tool}"
                wav_paths = sorted(
                    (path for path in tool_dir.iterdir() if path.is_file() and path.suffix.lower() == ".wav"),
                    key=lambda p: p.name,
                )
                for path in wav_paths:
                    utterance_id = path.relative_to(root).as_posix()
                    records.append(AudioRecord(utterance_id, speaker_id, tool, path, 1, "mlaad"))

    records.sort(key=lambda r: r.utterance_id)
    return tuple(records)


def _mlaad_book_narrator(stem: str) -> str | None:
    match = _MLAAD_BOOK_PATTERN.match(stem)
    if match is None:
        return None
    return MLAAD_EN_BOOK_TO_NARRATOR.get(match.group(1))


def _mlaad_en_narrator(record: AudioRecord) -> str | None:
    narrator = _mlaad_book_narrator(record.path.stem)
    if narrator is not None:
        return narrator
    return _mlaad_book_narrator(Path(record.utterance_id).stem)


def split_mlaad(
    records: Sequence[AudioRecord],
    seed: int,
    drop_heldout_narrators: bool = False,
) -> dict[str, tuple[AudioRecord, ...]]:
    """Split MLAAD records into narrator- and tool-family-disjoint English parts plus unseen-tool German test."""
    if not records:
        raise ValueError("Cannot split an empty MLAAD manifest.")

    assigned: dict[str, list[AudioRecord]] = {part: [] for part in MLAAD_PART_SPLITS}
    en_spoof_by_family: dict[str, list[AudioRecord]] = {}
    de_records: list[AudioRecord] = []

    for record in records:
        if record.label not in (0, 1):
            raise ValueError(f"Expected binary label 0 or 1, got {record.label!r}.")
        lang, sep, suffix = record.speaker_id.partition(":")
        if not sep or lang not in MLAAD_LANGUAGES or not suffix:
            raise ValueError(f"MLAAD record has invalid speaker_id {record.speaker_id!r}.")
        if record.label == 1 and (not record.attack_id or record.attack_id == "-"):
            raise ValueError(f"MLAAD spoof record requires a tool name in attack_id: {record.utterance_id!r}.")

        if lang == "de":
            de_records.append(record)
        elif record.label == 0:
            part = MLAAD_NARRATOR_PART.get(suffix)
            if part is None:
                raise ValueError(f"Unknown English MLAAD narrator {suffix!r}.")
            assigned[part].append(replace(record, split=MLAAD_PART_SPLITS[part]))
        else:
            family = mlaad_tool_family(record.attack_id)
            en_spoof_by_family.setdefault(family, []).append(record)

    tool_counts = {
        family: len({record.attack_id for record in fam_records})
        for family, fam_records in en_spoof_by_family.items()
    }
    total_tools = sum(tool_counts.values())

    forced_test_families = sorted(
        family
        for family, fam_records in en_spoof_by_family.items()
        if any(_is_xtts_tool(record.attack_id) for record in fam_records)
    )
    forced_test_set = set(forced_test_families)
    free_families = sorted(family for family in en_spoof_by_family if family not in forced_test_set)

    current_tools: dict[str, int] = {"train": 0, "dev": 0, "test": 0}
    for family in forced_test_families:
        current_tools["test"] += tool_counts[family]
        for record in en_spoof_by_family[family]:
            assigned["test"].append(replace(record, split=MLAAD_PART_SPLITS["test"]))

    if free_families and total_tools > 0:
        rng = np.random.default_rng(seed)
        shuffled = [free_families[int(index)] for index in rng.permutation(len(free_families))]
        ordered_families = sorted(shuffled, key=lambda fam: tool_counts[fam], reverse=True)
        targets = {part: total_tools * ratio for part, ratio in MLAAD_SPOOF_RATIOS.items()}
        tie_order = ("train", "test", "dev")
        typical_size = float(np.median([tool_counts[fam] for fam in free_families]))

        for family in ordered_families:
            size = tool_counts[family]
            if size > typical_size:
                eligible = [part for part in tie_order if current_tools[part] + size <= targets[part]]
            else:
                eligible = list(tie_order)
            best_part = max(
                eligible or tie_order,
                key=lambda part: (targets[part] - current_tools[part]) / targets[part],
            )
            split_name = MLAAD_PART_SPLITS[best_part]
            current_tools[best_part] += size
            for record in en_spoof_by_family[family]:
                assigned[best_part].append(replace(record, split=split_name))

    seen_en_families = {
        mlaad_tool_family(record.attack_id)
        for part in ("train", "dev")
        for record in assigned[part]
        if record.label == 1
    }

    if drop_heldout_narrators:
        dropped_train = 0
        kept_train: list[AudioRecord] = []
        for record in assigned["train"]:
            if record.label == 1:
                narrator = _mlaad_en_narrator(record)
                if narrator is not None and MLAAD_NARRATOR_PART.get(narrator) in {"dev", "test"}:
                    dropped_train += 1
                    continue
            kept_train.append(record)
        assigned["train"] = kept_train

        dropped_dev = 0
        kept_dev: list[AudioRecord] = []
        for record in assigned["dev"]:
            if record.label == 1:
                narrator = _mlaad_en_narrator(record)
                if narrator is not None and MLAAD_NARRATOR_PART.get(narrator) == "test":
                    dropped_dev += 1
                    continue
            kept_dev.append(record)
        assigned["dev"] = kept_dev

        logging.info(
            "MLAAD held-out narrator filter dropped %d train spoof clips and %d dev spoof clips",
            dropped_train,
            dropped_dev,
        )

    for part in ("train", "dev", "test"):
        bona = sum(1 for record in assigned[part] if record.label == 0)
        spoof = sum(1 for record in assigned[part] if record.label == 1)
        if bona == 0 or spoof == 0:
            raise ValueError(
                f"MLAAD split {part!r} lacks a class (bona fide: {bona}, spoof: {spoof})."
            )

    for record in de_records:
        if record.label == 0 or mlaad_tool_family(record.attack_id) not in seen_en_families:
            assigned["test_de"].append(replace(record, split=MLAAD_PART_SPLITS["test_de"]))

    return {
        part: tuple(sorted(assigned[part], key=lambda r: (r.utterance_id, r.speaker_id, str(r.path))))
        for part in ("train", "dev", "test", "test_de")
    }


def mixed_dev_records(
    asvspoof_dev: Sequence[AudioRecord],
    itw_dev: Sequence[AudioRecord],
    seed: int,
) -> tuple[AudioRecord, ...]:
    """Combine all ITW dev clips with a class-matched random subset of ASVspoof dev clips."""
    if any(record.split != "dev" for record in asvspoof_dev):
        raise ValueError("ASVspoof development records must all belong to the 'dev' split.")
    if any(record.split != "itw_dev" for record in itw_dev):
        raise ValueError("In-the-Wild development records must all belong to the 'itw_dev' split.")

    asv_sorted = sorted(asvspoof_dev, key=lambda r: (r.utterance_id, r.speaker_id, str(r.path)))
    itw_sorted = sorted(itw_dev, key=lambda r: (r.utterance_id, r.speaker_id, str(r.path)))
    rng = np.random.default_rng(seed)
    selected_asv: list[AudioRecord] = []
    for label in (0, 1):
        asv_class = [record for record in asv_sorted if record.label == label]
        itw_count = sum(1 for record in itw_sorted if record.label == label)
        take = min(len(asv_class), itw_count)
        if take > 0:
            chosen = rng.choice(len(asv_class), size=take, replace=False)
            selected_asv.extend(asv_class[int(index)] for index in sorted(chosen))
    return tuple(selected_asv) + tuple(itw_sorted)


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
    baseline_waveform: torch.Tensor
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
        baseline_preprocessor: WaveformPreprocessor | None = None,
        seed: int = 2026,
        random_crop_train: bool = False,
    ) -> None:
        if condition in {"augmented", "rawboost"} and any(record.split not in TRAIN_SPLITS for record in records):
            raise ValueError(
                f"Training augmentation {condition!r} is only available for training splits "
                f"({', '.join(sorted(TRAIN_SPLITS))})."
            )
        if not include_waveform and feature_extractor is None and baseline_preprocessor is None:
            raise ValueError("The dataset must return waveforms, features, or baseline waveforms.")
        if baseline_preprocessor is not None and baseline_preprocessor.sample_rate != preprocessor.sample_rate:
            raise ValueError("Baseline preprocessor must use the same sample rate as the primary preprocessor.")
        self.records = tuple(records)
        self.preprocessor = preprocessor
        self.condition = condition
        self.feature_extractor = feature_extractor
        self.include_waveform = include_waveform
        self.baseline_preprocessor = baseline_preprocessor
        self.seed = seed
        self.random_crop_train = random_crop_train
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
        baseline_preprocessor: WaveformPreprocessor | None = None,
    ) -> AudioDataset:
        """Create a dataset using the same waveform and feature settings across models."""
        return cls(
            records,
            WaveformPreprocessor.from_config(config),
            condition=condition,
            feature_extractor=FeatureExtractor.from_config(config) if include_features else None,
            include_waveform=include_waveform,
            baseline_preprocessor=baseline_preprocessor,
            seed=config["seed"],
            random_crop_train=bool(config.get("training", {}).get("random_crop", False)),
        )

    def set_epoch(self, epoch: int) -> None:
        """Set the training RNG epoch before iterating a loader with non-persistent workers."""
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> AudioSample:
        record = self.records[index]
        decoded = load_audio(record.path, self.preprocessor.sample_rate)
        is_train = record.split in TRAIN_SPLITS
        epoch = self.epoch if is_train else 0
        crop = "random" if (self.random_crop_train and is_train) else None
        sample: AudioSample = {
            "label": record.label,
            "utterance_id": record.utterance_id,
            "speaker_id": record.speaker_id,
        }
        prepared = None
        if self.include_waveform or self.feature_extractor is not None:
            rng = utterance_rng(self.seed, record.utterance_id, epoch)
            prepared = self.preprocessor(decoded, condition=self.condition, rng=rng, crop=crop)
            if self.include_waveform:
                sample["waveform"] = torch.from_numpy(prepared)
            if self.feature_extractor is not None:
                sample["features"] = torch.from_numpy(self.feature_extractor(prepared))
        if self.baseline_preprocessor is not None:
            if prepared is not None and self.baseline_preprocessor == self.preprocessor and crop is None:
                baseline_waveform = prepared
            else:
                baseline_rng = utterance_rng(self.seed, record.utterance_id, epoch)
                baseline_waveform = self.baseline_preprocessor(decoded, condition=self.condition, rng=baseline_rng)
            sample["baseline_waveform"] = torch.from_numpy(baseline_waveform)
        return sample
