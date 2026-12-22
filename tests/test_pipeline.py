"""Exercise the pipeline with generated recordings and local test checkpoints."""

import csv
import hashlib
import json
import logging
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pytest
import soundfile as sf
import torch
from scipy import fft
from torch import nn

from src.baseline import AASISTBaseline, baseline_preprocessor
from src.dataset import (
    PROTOCOLS,
    AudioDataset,
    AudioRecord,
    bce_pos_weight,
    load_asvspoof_manifests,
    load_custom_phone_manifest,
    load_in_the_wild_manifest,
    load_mlaad_manifest,
    mixed_dev_records,
    mlaad_tool_family,
    select_training_records,
    split_in_the_wild,
    split_mlaad,
)
from src.degradations import (
    ChannelDegradation,
    add_noise,
    crop_waveform,
    full_telephony,
    mp3_codec,
    mulaw_codec,
    short_clip,
    telephone_bandpass,
)
from src.evaluate import (
    _training_signature,
    calibration_cost,
    error_rates,
    evaluate,
    fit_lr_calibration,
    summarize_scores,
)
from src.evaluate import test_hypotheses as compute_hypothesis_intervals
from src.features import FeatureExtractor, WaveformPreprocessor, _delta, load_audio, load_config
from src.forensic_report import examine_audio, file_sha256, likelihood_ratio
from src.models import LCNNLSTM, MODEL_MODES, ForensicAudioCNN, build_model, load_cnn_checkpoint
from src.rawboost import rawboost
from src.train import _dev_feature_loader, mixed_training_sampler, train


@pytest.fixture(scope="session", autouse=True)
def cpu_threads():
    """Keep the small CPU tests independent of the host's thread count."""
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def waveform():
    time = np.arange(64000, dtype=np.float32) / 16000
    return (0.2 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)


def test_bandpass_and_codec():
    time = np.arange(16000) / 16000
    phase = 2 * np.pi * time
    samples = 0.2 * (np.sin(1000 * phase) + np.sin(5000 * phase))
    filtered = telephone_bandpass(samples)
    amplitude = [2 * abs(np.mean(filtered * np.exp(-1j * hz * phase))) for hz in (1000, 5000)]
    assert filtered.shape == samples.shape and filtered.dtype == np.float32
    assert amplitude[0] == pytest.approx(0.2, abs=0.01)
    assert amplitude[1] < 0.01
    ramp = np.linspace(-1, 1, 5000, dtype=np.float32)
    decoded = mulaw_codec(ramp)
    assert len(np.unique(decoded)) <= 256
    assert np.max(np.abs(decoded - ramp)) < 0.025
    assert mulaw_codec(np.array([0], dtype=np.float32)).item() == 0


@pytest.mark.parametrize("color", ["white", "pink"])
def test_seeded_noise_reaches_requested_snr(waveform, color):
    noisy = add_noise(waveform, 10, color=color, rng=np.random.default_rng(8))
    actual_snr = 10 * np.log10(np.mean(waveform ** 2) / np.mean((noisy - waveform) ** 2))
    assert actual_snr == pytest.approx(10, abs=0.001)
    np.testing.assert_array_equal(noisy, add_noise(waveform, 10, color=color, rng=np.random.default_rng(8)))


def test_clip_padding_and_telephony(waveform):
    assert short_clip(waveform).shape == (32000,)
    np.testing.assert_array_equal(crop_waveform(waveform, 1000, crop="start"), waveform[:1000])
    config = load_config()
    prepared = WaveformPreprocessor.from_config(config)(waveform, condition="short_2s")
    assert prepared.shape == (64000,)
    np.testing.assert_array_equal(prepared[:32000], waveform[16000:48000])
    np.testing.assert_array_equal(prepared[32000:], waveform[16000:48000])
    assert prepared[32000:].any()

    legacy_config = load_config()
    legacy_config["audio"].pop("pad")
    zero_padded = WaveformPreprocessor.from_config(legacy_config)(waveform, condition="short_2s")
    assert zero_padded.shape == (64000,)
    np.testing.assert_array_equal(zero_padded[:32000], waveform[16000:48000])
    assert not zero_padded[32000:].any()

    phone = full_telephony(waveform, rng=np.random.default_rng(9))
    assert phone.shape == waveform.shape and not np.array_equal(phone, waveform)
    np.testing.assert_array_equal(phone, full_telephony(waveform, rng=np.random.default_rng(9)))


@pytest.mark.parametrize("algo", [4, 5])
def test_rawboost_seeded_finite_and_algorithms(waveform, algo):
    settings = dict(load_config()["augmentation"]["rawboost"], algo=algo)
    boosted = rawboost(waveform, 16000, settings, np.random.default_rng(42))
    repeated = rawboost(waveform, 16000, settings, np.random.default_rng(42))
    different = rawboost(waveform, 16000, settings, np.random.default_rng(43))
    assert boosted.shape == waveform.shape and boosted.dtype == np.float32
    assert np.isfinite(boosted).all()
    assert not np.array_equal(boosted, waveform)
    np.testing.assert_array_equal(boosted, repeated)
    assert not np.array_equal(boosted, different)
    zeros = np.zeros(1600, dtype=np.float32)
    zero_out = rawboost(zeros, 16000, settings, np.random.default_rng(42))
    assert zero_out.shape == zeros.shape and zero_out.dtype == np.float32
    assert not zero_out.any()


def test_rawboost_rejects_unknown_algorithms(waveform):
    settings = dict(load_config()["augmentation"]["rawboost"])
    for invalid in (0, 1, 3, 6):
        settings["algo"] = invalid
        with pytest.raises(ValueError, match="Unsupported RawBoost algorithm"):
            rawboost(waveform, 16000, settings, np.random.default_rng(1))


@pytest.mark.parametrize(("kind", "bins"), [("lfcc", 60), ("log_mel", 64)])
def test_feature_shapes_and_cnn_backward(waveform, kind, bins):
    config = load_config()
    config["features"]["type"] = kind
    features = FeatureExtractor.from_config(config)(waveform)
    assert features.shape == (1, bins, 398)
    assert features.dtype == np.float32 and np.isfinite(features).all()
    model = ForensicAudioCNN.from_config(config)
    batch = torch.from_numpy(np.stack([features, features * 0.8]))
    output = model(batch)
    assert output.shape == (2,)
    nn.BCEWithLogitsLoss()(output, torch.tensor([0.0, 1.0])).backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())


def test_fixed_and_condition_thresholds():
    labels = [0, 0, 1, 1]
    dev = summarize_scores(labels, [-2, -1, 1, 2])
    shifted = summarize_scores(labels, [1, 2, 4, 5], dev["threshold_clean"])
    assert dev["eer_percent"] == 0 and dev["roc_auc"] == 1
    assert shifted["threshold_clean"] == dev["threshold_clean"]
    assert shifted["far_at_clean"] == 1 and shifted["miss_at_clean"] == 0
    assert shifted["far_at_condition_eer"] == shifted["miss_at_condition_eer"] == 0
    assert error_rates([0, 1], [1, 1], 1) == (1, 0)
    assert summarize_scores([0, 1], [0, 0])["eer_percent"] == 50


def test_lr_removes_dev_prior_and_rewards_separation():
    neutral = fit_lr_calibration([0, 0, 0, 1], [0, 0, 0, 0], seed=8)
    assert likelihood_ratio(0, neutral)[0] == pytest.approx(1, abs=0.002)
    scores = np.array([-3.0, -2.0, 2.0, 3.0])
    labels = np.array([0, 0, 1, 1])
    calibrated = fit_lr_calibration(labels, scores, seed=8)
    assert likelihood_ratio(-2, calibrated)[0] < 1 < likelihood_ratio(2, calibrated)[0]
    assert calibration_cost(labels, scores, calibrated) < 1


@pytest.fixture
def small_protocols(tmp_path, waveform):
    protocols = tmp_path / "ASVspoof2019_LA_cm_protocols"
    protocols.mkdir()
    for index, (split, name) in enumerate(PROTOCOLS.items()):
        audio_dir = tmp_path / f"ASVspoof2019_LA_{split}" / "flac"
        audio_dir.mkdir(parents=True)
        rows = []
        for trial, label in enumerate(("bonafide", "spoof", "spoof")):
            utterance = f"{split}_{trial}"
            rows.append(f"speaker_{index} {utterance} - - {label}")
            samples = waveform[:40000] if trial == 0 else waveform[::2]
            sf.write(audio_dir / f"{utterance}.flac", samples, 16000)
        (protocols / name).write_text("\n".join(rows), encoding="utf-8")
    return protocols


def test_protocol_integrity_and_training_subset(tmp_path, small_protocols):
    manifests = load_asvspoof_manifests(tmp_path)
    assert bce_pos_weight(manifests["train"]) == 0.5
    balanced = select_training_records(manifests["train"], balanced=True)
    assert len(balanced) == 2 and sorted(record.label for record in balanced) == [0, 1]
    dataset = AudioDataset.from_config(balanced, load_config(), include_waveform=False)
    assert dataset[0]["features"].shape == (1, 60, 398)
    assert "waveform" not in dataset[0]
    with pytest.raises(ValueError, match="rawboost"):
        AudioDataset.from_config(manifests["dev"], load_config(), condition="rawboost")
    dev_file = small_protocols / PROTOCOLS["dev"]
    dev_file.write_text(dev_file.read_text().replace("speaker_1", "speaker_0"))
    with pytest.raises(ValueError, match="split leakage"):
        load_asvspoof_manifests(tmp_path)


def test_all_training_modes_save_reloadable_checkpoints(tmp_path, small_protocols):
    config = load_config()
    config["dataset"]["root"] = str(tmp_path)
    config["training"].update(device="cpu", num_workers=0, batch_size=3, epochs=1)
    for key, mode in MODEL_MODES.items():
        checkpoint, history = tmp_path / f"{key}.pt", tmp_path / f"{key}.json"
        config["paths"].update({f"{key}_checkpoint": str(checkpoint), f"{key}_history": str(history)})
        rows = train(config, mode)
        assert set(rows[0]["dev"]) == {"loss", "auc", "eer_percent"}
        assert load_cnn_checkpoint(checkpoint)[1]["mode"] == mode
        assert json.loads(history.read_text())["epochs"] == rows


def test_clean_dev_cache_preserves_features_and_reuses_them(tmp_path, small_protocols, monkeypatch):
    config = load_config()
    config["training"]["dev_feature_cache_dir"] = str(tmp_path / "cache")
    records = load_asvspoof_manifests(tmp_path)["dev"]
    data = AudioDataset.from_config(records, config, include_waveform=False)
    source = torch.utils.data.DataLoader(data, batch_size=2)
    expected = list(source)
    device = torch.device("cpu")
    first = _dev_feature_loader(data, source, config, device)

    def unexpected_decode(dataset, index):
        pytest.fail("Reused development features should be loaded from the cache.")

    monkeypatch.setattr(AudioDataset, "__getitem__", unexpected_decode)
    second = _dev_feature_loader(data, source, config, device)
    for actual in (list(first), list(second)):
        assert len(actual) == len(expected)
        for cached, original in zip(actual, expected):
            assert torch.equal(cached["features"], original["features"])
            assert torch.equal(cached["label"], original["label"])


def test_paired_speaker_effects_hold_threshold_fixed():
    labels = np.array([0, 1, 0, 1], dtype=np.int64)
    clean = np.array([-1, 1, -1, 1], dtype=float)
    phone = -clean
    records = [AudioRecord(str(i), f"speaker_{i//2}", "-", Path("unused"), int(label), "eval")
               for i, label in enumerate(labels)]
    outputs = {
        "clean": {"model_a": clean, "model_b": clean, "model_c": clean, "baseline": clean},
        "full_telephony": {"model_a": phone, "model_b": clean, "model_c": clean, "baseline": phone},
    }
    thresholds = {"model_a": 1.0, "model_b": 1.0, "model_c": 1.0, "baseline": 1.0}
    results = compute_hypothesis_intervals(
        records, labels, outputs, thresholds=thresholds, seed=10, replicates=20, level=0.95, substantial_pp=5.0,
    )
    assert results["valid_replicates"] == 20
    assert set(results["effects"]) == {
        "H1", "H2_model_b", "H2_model_c", "H3_model_a", "H3_model_b", "H3_model_c", "H3_baseline"
    }
    for key in ("H1", "H2_model_b", "H2_model_c", "H3_model_a", "H3_baseline"):
        contrast = results["effects"][key]
        assert contrast["supported"] and contrast["difference_pp"] == 100
        assert contrast["ci_lower_pp"] == contrast["ci_upper_pp"] == 100
    for key in ("H3_model_b", "H3_model_c"):
        assert results["effects"][key]["difference_pp"] == 0

    no_baseline = compute_hypothesis_intervals(
        records, labels,
        {"clean": {"model_a": clean, "model_b": clean, "model_c": clean},
         "full_telephony": {"model_a": phone, "model_b": clean, "model_c": clean}},
        thresholds={"model_a": 1.0, "model_b": 1.0, "model_c": 1.0},
        seed=10, replicates=20, level=0.95, substantial_pp=5.0,
    )
    assert "H3_baseline" not in no_baseline["effects"]


def test_aasist_adapter_requires_exact_length_and_keeps_spoof_positive_scores():
    class MockUpstream(nn.Module):
        def forward(self, samples):
            assert samples.shape == (2, 64600)
            genuine_logit = samples[:, 0]
            return None, torch.stack((-genuine_logit, genuine_logit), dim=1)

    adapter = AASISTBaseline(MockUpstream(), 64600, torch.device("cpu"))
    samples = torch.zeros(2, 64600)
    samples[:, 0] = torch.tensor([0.2, -0.3])
    scores = adapter.score(samples)
    torch.testing.assert_close(scores, torch.tensor([-0.2, 0.3]))
    with pytest.raises(ValueError, match="64600"):
        adapter.score(torch.zeros(2, 64000))


def test_aasist_baseline_input_starts_at_zero_and_repeat_pads(tmp_path):
    long_clip = np.linspace(-0.5, 0.5, 80000, dtype=np.float32)
    short_clip_audio = np.linspace(0.1, 0.9, 30000, dtype=np.float32)
    long_path, short_path = tmp_path / "long.wav", tmp_path / "short.wav"
    sf.write(long_path, long_clip, 16000, subtype="FLOAT")
    sf.write(short_path, short_clip_audio, 16000, subtype="FLOAT")
    records = [
        AudioRecord("long", "spk", "-", long_path, 0, "eval"),
        AudioRecord("short", "spk", "-", short_path, 1, "eval"),
    ]
    config = load_config()
    prep = baseline_preprocessor(config, "aasist")
    assert prep.num_samples == 64600 and prep.crop == "start" and prep.pad == "repeat"
    dataset = AudioDataset.from_config(
        records, config, condition="clean", include_features=False, include_waveform=False,
        baseline_preprocessor=prep,
    )
    long_out = dataset[0]["baseline_waveform"].numpy()
    short_out = dataset[1]["baseline_waveform"].numpy()
    assert long_out.shape == (64600,) and short_out.shape == (64600,)
    np.testing.assert_allclose(long_out, long_clip[:64600], atol=1e-6)
    np.testing.assert_allclose(short_out, np.resize(short_clip_audio, 64600), atol=1e-6)


def test_in_the_wild_and_only_real_custom_loaders(tmp_path, waveform):
    assert load_in_the_wild_manifest(tmp_path / "missing") == ()
    itw_root = tmp_path / "in_the_wild"
    itw_root.mkdir()
    sf.write(itw_root / "clip_a.wav", waveform[:16000], 16000)
    sf.write(itw_root / "clip_b.wav", waveform[:16000], 16000)
    (itw_root / "meta.csv").write_text(
        "file,speaker,label\nclip_a.wav,Speaker A,bona-fide\nclip_b.wav,Speaker B,spoof\n",
        encoding="utf-8",
    )
    itw_records = load_in_the_wild_manifest(itw_root)
    assert len(itw_records) == 2
    assert itw_records[0].utterance_id == "clip_a" and itw_records[0].label == 0
    assert itw_records[1].utterance_id == "clip_b" and itw_records[1].label == 1
    assert all(record.attack_id == "-" and record.split == "in_the_wild" for record in itw_records)

    custom_real = tmp_path / "custom_only_real"
    (custom_real / "real").mkdir(parents=True)
    sf.write(custom_real / "real" / "voice.wav", waveform[:16000], 16000)
    real_records = load_custom_phone_manifest(custom_real)
    assert len(real_records) == 1 and real_records[0].label == 0

    custom_empty = tmp_path / "custom_empty"
    custom_empty.mkdir()
    assert load_custom_phone_manifest(custom_empty) == ()


@pytest.fixture
def calibrated_models(tmp_path, waveform):
    config = load_config()
    config["paths"].update(results_dir=str(tmp_path), reports_dir=str(tmp_path / "reports"))
    audio = tmp_path / "synthetic.wav"
    sf.write(audio, waveform, 16000)
    labels, scores = [0, 0, 1, 1], [-2, -1, 1, 2]
    stats = summarize_scores(labels, scores)
    models = {}
    names = {"model_a": "Model A", "model_b": "Model B", "model_c": "Model C"}
    for key, mode in MODEL_MODES.items():
        checkpoint = tmp_path / f"{key}.pt"
        config["paths"][f"{key}_checkpoint"] = str(checkpoint)
        torch.save({"format_version": 1, "mode": mode, "epoch": 1, "config": config,
                    "model_state_dict": ForensicAudioCNN.from_config(config).state_dict()}, checkpoint)
        models[key] = {
            "model": {"name": names[key], "checkpoint_version": "test", "checkpoint_sha256": file_sha256(checkpoint)},
            "threshold": stats["threshold_clean"], "dev_metrics": stats,
            "lr_calibration": fit_lr_calibration(labels, scores, config["seed"]),
        }
    (tmp_path / "calibration.json").write_text(json.dumps({"schema_version": 1, "models": models}), encoding="utf-8")
    return config, models, audio


def test_forensic_report_checks_checkpoint_and_records_chain_of_custody(tmp_path, calibrated_models):
    config, models, audio = calibrated_models
    checkpoint = config["paths"]["model_a_checkpoint"]
    markdown, result = examine_audio(audio, checkpoint, models["model_a"], tmp_path, device="cpu")
    report = json.loads(result.read_text(encoding="utf-8"))
    assert report["sha256"] == hashlib.sha256(audio.read_bytes()).hexdigest()
    assert report["duration_seconds"] == 4 and report["sample_rate_hz"] == 16000
    assert report["model"]["checkpoint_sha256"] == file_sha256(checkpoint)
    assert report["likelihood_ratio_spoof_to_genuine"] > 0
    assert "torch" in report["software_versions"]
    assert "investigative lead, not standalone proof" in markdown.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="Checkpoint hash"):
        examine_audio(audio, config["paths"]["model_b_checkpoint"], models["model_a"], tmp_path, device="cpu")


def test_calibration_only_uses_saved_cnns_and_clean_dev(tmp_path, small_protocols, calibrated_models, monkeypatch):
    from app import AudioComparison

    config, _, audio = calibrated_models
    config["dataset"]["root"] = str(tmp_path)
    config["training"]["num_workers"] = 0
    for split in ("train", "eval"):
        (tmp_path / f"ASVspoof2019_LA_{split}").rename(tmp_path / f"unavailable_{split}")

    def fail_baseline(*args, **kwargs):
        pytest.fail("CNN-only calibration must not load the baseline.")

    monkeypatch.setattr("src.evaluate.load_baseline", fail_baseline)
    result = evaluate(config, "aasist", "cpu", calibration_only=True)
    assert set(result["models"]) == set(MODEL_MODES)
    assert json.loads((tmp_path / "calibration.json").read_text()) == result
    assert not (tmp_path / "metrics.json").exists()
    rows, _, reports = AudioComparison(config, "cpu").analyze(audio, simulate=False)
    assert len(rows) == 4 and len(reports) == 6


def test_gradio_comparison_scores_all_models_and_builds_ui(calibrated_models):
    import gradio as gr
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app import AudioComparison, build_app

    config, _, audio = calibrated_models
    comparison = AudioComparison(config, "cpu")
    rows, figure, reports = comparison.analyze(audio, simulate=True)
    assert len(rows) == 4 and all(len(row) == 4 for row in rows)
    assert figure.axes[0].get_ylabel() == "Frequency (kHz)"
    assert len(reports) == 6 and all(Path(report).is_file() for report in reports)
    for path in map(Path, reports):
        if path.suffix == ".json":
            assert json.loads(path.read_text())["condition"] == "full_telephony"
    demo = build_app(comparison)
    audio_config = next(c for c in demo.get_config_file()["components"] if c["type"] == "audio")
    assert audio_config["props"]["sources"] == ["upload", "microphone"]
    table_config = next(c for c in demo.get_config_file()["components"] if c["type"] == "dataframe")
    assert table_config["props"]["headers"] == [
        "Measurement", "Model A · Clean", "Model B · Telephone", "Model C · RawBoost"
    ]
    mounted = gr.mount_gradio_app(FastAPI(), demo, path="/", allowed_paths=[str(comparison.report_dir)])
    with TestClient(mounted) as client:
        assert client.get("/").status_code == 200
        upload = client.post("/gradio_api/upload", files={"files": (audio.name, audio.read_bytes(), "audio/wav")})
        assert upload.status_code == 200, upload.text
        result = client.post("/gradio_api/run/analyze", json={
            "data": [{"path": upload.json()[0], "meta": {"_type": "gradio.FileData"}}, True],
        })
        assert result.status_code == 200, result.text
        assert result.json()["data"][0]["data"][0][0] == "Raw spoof score"
        report_file = next(item for item in result.json()["data"][2] if item["path"].endswith(".json"))
        encoded_path = quote(Path(report_file["path"]).as_posix(), safe="/:")
        download = client.get(f"/gradio_api/file={encoded_path}")
        assert download.status_code == 200, download.text
        assert download.json()["condition"] == "full_telephony"


def test_gradio_legacy_two_models_and_required_rawboost_calibration(tmp_path, calibrated_models):
    from app import AudioComparison

    config, models, audio = calibrated_models
    models.pop("model_c")
    (tmp_path / "calibration.json").write_text(json.dumps({"schema_version": 1, "models": models}))
    with pytest.raises(ValueError, match="Calibration is missing model_c"):
        AudioComparison(config, "cpu")

    config["paths"].pop("model_c_checkpoint")
    comparison = AudioComparison(config, "cpu")
    rows, _, reports = comparison.analyze(audio, simulate=False)
    assert set(comparison.models) == {"model_a", "model_b"}
    assert all(len(row) == 3 for row in rows)
    assert len(reports) == 4


def test_full_evaluate_with_three_models_and_fake_baseline(tmp_path, waveform, monkeypatch):
    la_root = tmp_path / "la"
    protocols = la_root / "ASVspoof2019_LA_cm_protocols"
    protocols.mkdir(parents=True)
    time = np.arange(64000, dtype=np.float32) / 16000
    spoof_wave = (0.2 * np.sin(2 * np.pi * 880 * time)).astype(np.float32)
    for split, filename in PROTOCOLS.items():
        audio_dir = la_root / f"ASVspoof2019_LA_{split}" / "flac"
        audio_dir.mkdir(parents=True)
        lines = []
        trials = (
            (f"{split}_s0", f"{split}_0", "-", "bonafide", waveform[:40000]),
            (f"{split}_s0", f"{split}_1", "A07", "spoof", spoof_wave[:40000]),
            (f"{split}_s1", f"{split}_2", "-", "bonafide", waveform[:48000]),
            (f"{split}_s1", f"{split}_3", "A08", "spoof", spoof_wave[:48000]),
        )
        for speaker, utt, attack, label, samples in trials:
            lines.append(f"{speaker} {utt} - {attack} {label}")
            sf.write(audio_dir / f"{utt}.flac", samples, 16000)
        (protocols / filename).write_text("\n".join(lines), encoding="utf-8")

    custom_root = tmp_path / "custom_phone"
    (custom_root / "real").mkdir(parents=True)
    sf.write(custom_root / "real" / "only_real.wav", waveform[:32000], 16000)

    itw_root = tmp_path / "in_the_wild"
    itw_root.mkdir()
    itw_rows = [
        ("itw_0.wav", "celeb_0", "bona-fide", waveform[:32000]),
        ("itw_1.wav", "celeb_0", "spoof", spoof_wave[:32000]),
        ("itw_2.wav", "celeb_1", "bona-fide", waveform[:40000]),
        ("itw_3.wav", "celeb_1", "spoof", spoof_wave[:40000]),
    ]
    meta_lines = ["file,speaker,label"]
    for fname, speaker, label, samples in itw_rows:
        sf.write(itw_root / fname, samples, 16000)
        meta_lines.append(f"{fname},{speaker},{label}")
    (itw_root / "meta.csv").write_text("\n".join(meta_lines) + "\n", encoding="utf-8")

    results_dir = tmp_path / "results"
    fake_aasist_ckpt = tmp_path / "AASIST.pth"
    fake_aasist_ckpt.write_bytes(b"fake-aasist-weights")

    config = load_config()
    config["dataset"].update(
        root=str(la_root), custom_phone_root=str(custom_root), in_the_wild_root=str(itw_root),
    )
    config["training"].update(device="cpu", num_workers=0, batch_size=4, epochs=1)
    config["evaluation"].update(batch_size=4, baseline_batch_size=2, bootstrap_replicates=10)
    config["baseline"]["aasist_checkpoint"] = str(fake_aasist_ckpt)
    config["paths"].update(results_dir=str(results_dir), reports_dir=str(results_dir / "reports"))
    for key in MODEL_MODES:
        config["paths"].update({
            f"{key}_checkpoint": str(tmp_path / f"{key}.pt"),
            f"{key}_history": str(tmp_path / f"{key}_history.json"),
        })
    for mode in MODEL_MODES.values():
        train(config, mode)

    class FakeBaseline:
        def score(self, waveforms: torch.Tensor) -> torch.Tensor:
            assert waveforms.ndim == 2 and waveforms.shape[-1] == 64600
            return (waveforms[:, 1:] - waveforms[:, :-1]).abs().mean(dim=-1)

    monkeypatch.setattr("src.evaluate.load_baseline", lambda cfg, backend, device: FakeBaseline())
    metrics = evaluate(config, "aasist", "cpu")

    assert (results_dir / "metrics.json").is_file()
    assert (results_dir / "summary_table.csv").is_file()
    assert (results_dir / "per_attack.csv").is_file()
    with (results_dir / "per_attack.csv").open(encoding="utf-8", newline="") as handle:
        per_attack_rows = list(csv.DictReader(handle))
    assert len(per_attack_rows) == 6 * 4 * 2

    scores_dir = results_dir / "scores"
    expected_score_files = [
        "dev_clean", *config["evaluation"]["conditions"],
        "custom_phone", "in_the_wild", "in_the_wild_telephony",
    ]
    for stem in expected_score_files:
        score_path = scores_dir / f"{stem}.csv"
        assert score_path.is_file()
        with score_path.open(encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            assert next(reader) == [
                "utterance_id", "speaker_id", "attack_id", "label",
                "model_a", "model_b", "model_c", "baseline",
            ]

    scored_conditions = {row["condition"] for row in metrics["conditions"]}
    assert "custom_phone" not in scored_conditions
    assert {"in_the_wild", "in_the_wild_telephony"} <= scored_conditions
    assert set(metrics["hypotheses"]["effects"]) == {
        "H1", "H2_model_b", "H2_model_c", "H3_model_a", "H3_model_b", "H3_model_c", "H3_baseline",
    }
    assert set(metrics["hypotheses"]["in_the_wild"]["effects"]) == {
        "model_a_minus_model_b", "model_a_minus_model_c", "model_b_minus_model_c",
    }
    for figure_name in (
        "roc_clean_vs_telephony", "eer_by_condition", "fixed_threshold_error_rates",
        "telephony_score_distributions", "spectrogram_clean_vs_telephony",
    ):
        figure_path = results_dir / "figures" / f"{figure_name}.png"
        assert figure_path.is_file() and figure_path.stat().st_size > 0

    no_base_results = tmp_path / "results_no_baseline"
    config["paths"]["results_dir"] = str(no_base_results)
    metrics_none = evaluate(config, "none", "cpu")
    assert "baseline" not in metrics_none["calibration"]
    assert "H3_baseline" not in metrics_none["hypotheses"]["effects"]
    assert all(row["model"] != "baseline" for row in metrics_none["conditions"])

    ckpt_c_path = Path(config["paths"]["model_c_checkpoint"])
    ckpt_c = torch.load(ckpt_c_path, map_location="cpu", weights_only=True)
    ckpt_c["config"]["training"]["epochs"] = 99
    torch.save(ckpt_c, ckpt_c_path)
    with pytest.raises(ValueError, match="differs in model, training, or dataset subset settings"):
        evaluate(config, "none", "cpu")


def test_split_in_the_wild_disjoint_deterministic_and_balanced():
    records: list[AudioRecord] = []
    idx = 0
    for spk in range(10):
        n_genuine = 2 + (spk % 3)
        n_spoof = 1 + (spk % 2)
        for _ in range(n_genuine):
            records.append(AudioRecord(f"utt_{idx:03d}", f"spk_{spk:02d}", "-", Path(f"{idx}.wav"), 0, "in_the_wild"))
            idx += 1
        for _ in range(n_spoof):
            records.append(AudioRecord(f"utt_{idx:03d}", f"spk_{spk:02d}", "-", Path(f"{idx}.wav"), 1, "in_the_wild"))
            idx += 1

    splits = split_in_the_wild(records, seed=2026)
    assert set(splits) == {"train", "dev", "test"}
    for part, part_records in splits.items():
        assert part_records
        assert all(record.split == f"itw_{part}" for record in part_records)
        assert {record.label for record in part_records} == {0, 1}

    spk_train = {record.speaker_id for record in splits["train"]}
    spk_dev = {record.speaker_id for record in splits["dev"]}
    spk_test = {record.speaker_id for record in splits["test"]}
    assert not (spk_train & spk_dev)
    assert not (spk_train & spk_test)
    assert not (spk_dev & spk_test)
    assert spk_train | spk_dev | spk_test == {f"spk_{i:02d}" for i in range(10)}

    all_out = [record for part_records in splits.values() for record in part_records]
    assert len(all_out) == len(records)
    assert {(r.utterance_id, r.speaker_id, r.label) for r in all_out} == {
        (r.utterance_id, r.speaker_id, r.label) for r in records
    }

    assert split_in_the_wild(records, seed=2026) == splits
    assert split_in_the_wild(list(reversed(records)), seed=2026) == splits
    perm = np.random.default_rng(99).permutation(len(records))
    shuffled = [records[int(i)] for i in perm]
    assert split_in_the_wild(shuffled, seed=2026) == splits

    two_speakers = [r for r in records if r.speaker_id in {"spk_00", "spk_01"}]
    with pytest.raises(ValueError):
        split_in_the_wild(two_speakers, seed=2026)

    one_spoof_speaker = [
        AudioRecord(f"g_{i}", f"s_{i}", "-", Path(f"g_{i}.wav"), 0, "in_the_wild") for i in range(4)
    ] + [AudioRecord("p_0", "s_0", "-", Path("p_0.wav"), 1, "in_the_wild")]
    with pytest.raises(ValueError):
        split_in_the_wild(one_spoof_speaker, seed=2026)


def test_audio_dataset_itw_augmentation_and_epoch_rng(tmp_path, waveform):
    clip_path = tmp_path / "clip.wav"
    sf.write(clip_path, waveform[:16000], 16000)
    itw_train = AudioRecord("itw_t", "spk_0", "-", clip_path, 0, "itw_train")
    itw_dev = AudioRecord("itw_d", "spk_1", "-", clip_path, 0, "itw_dev")
    itw_test = AudioRecord("itw_e", "spk_2", "-", clip_path, 0, "itw_test")

    config = load_config()
    config["augmentation"]["probability"] = 1.0
    config["augmentation"]["rawboost"]["probability"] = 1.0

    for record in (itw_dev, itw_test):
        for cond in ("augmented", "rawboost"):
            with pytest.raises(ValueError):
                AudioDataset.from_config([record], config, condition=cond, include_features=False)

    for cond in ("augmented", "rawboost"):
        ds = AudioDataset.from_config([itw_train], config, condition=cond, include_features=False, include_waveform=True)
        assert ds[0]["waveform"].shape == (64000,)

    ds_train = AudioDataset.from_config(
        [itw_train], config, condition="rawboost", include_features=False, include_waveform=True
    )
    ds_train.set_epoch(1)
    first_epoch = ds_train[0]["waveform"]
    ds_train.set_epoch(2)
    second_epoch = ds_train[0]["waveform"]
    assert not torch.equal(first_epoch, second_epoch)

    ds_dev = AudioDataset.from_config(
        [itw_dev], config, condition="full_telephony", include_features=False, include_waveform=True
    )
    ds_dev.set_epoch(1)
    dev_epoch_1 = ds_dev[0]["waveform"]
    ds_dev.set_epoch(2)
    dev_epoch_2 = ds_dev[0]["waveform"]
    assert torch.equal(dev_epoch_1, dev_epoch_2)


def test_mixed_dev_records_balance_and_validation():
    asv_dev = [
        AudioRecord(f"asv_g_{i}", "asv_s0", "-", Path(f"asv_g_{i}.flac"), 0, "dev") for i in range(10)
    ] + [
        AudioRecord(f"asv_s_{i}", "asv_s1", "A01", Path(f"asv_s_{i}.flac"), 1, "dev") for i in range(20)
    ]
    itw_dev = [
        AudioRecord(f"itw_g_{i}", "itw_s0", "-", Path(f"itw_g_{i}.wav"), 0, "itw_dev") for i in range(4)
    ] + [
        AudioRecord(f"itw_s_{i}", "itw_s0", "-", Path(f"itw_s_{i}.wav"), 1, "itw_dev") for i in range(2)
    ]

    mixed = mixed_dev_records(asv_dev, itw_dev, seed=2026)
    assert len(mixed) == 12
    assert len({record.utterance_id for record in mixed}) == 12
    assert {record.utterance_id for record in itw_dev} <= {record.utterance_id for record in mixed}
    assert Counter((record.split, record.label) for record in mixed) == {
        ("dev", 0): 4,
        ("dev", 1): 2,
        ("itw_dev", 0): 4,
        ("itw_dev", 1): 2,
    }
    assert mixed_dev_records(list(reversed(asv_dev)), list(reversed(itw_dev)), seed=2026) == mixed

    small_asv = [record for record in asv_dev if record.label == 0][:2] + [
        record for record in asv_dev if record.label == 1
    ]
    capped = mixed_dev_records(small_asv, itw_dev, seed=2026)
    assert Counter((record.split, record.label) for record in capped) == {
        ("dev", 0): 2,
        ("dev", 1): 2,
        ("itw_dev", 0): 4,
        ("itw_dev", 1): 2,
    }

    bad_train = AudioRecord("bad_t", "s", "-", Path("bad.flac"), 0, "train")
    bad_itw_test = AudioRecord("bad_e", "s", "-", Path("bad.wav"), 0, "itw_test")
    with pytest.raises(ValueError):
        mixed_dev_records([*asv_dev, bad_train], itw_dev, seed=2026)
    with pytest.raises(ValueError):
        mixed_dev_records(asv_dev, [*itw_dev, bad_itw_test], seed=2026)
    with pytest.raises(ValueError):
        mixed_dev_records(itw_dev, itw_dev, seed=2026)
    with pytest.raises(ValueError):
        mixed_dev_records(asv_dev, asv_dev, seed=2026)


def test_mixed_training_sampler_balances_four_cells():
    records = (
        [AudioRecord(f"ag_{i}", "as", "-", Path("a.flac"), 0, "train") for i in range(10)]
        + [AudioRecord(f"as_{i}", "as", "A01", Path("a.flac"), 1, "train") for i in range(90)]
        + [AudioRecord(f"ig_{i}", "is", "-", Path("i.wav"), 0, "itw_train") for i in range(60)]
        + [AudioRecord(f"is_{i}", "is", "-", Path("i.wav"), 1, "itw_train") for i in range(15)]
    )
    sampler = mixed_training_sampler(records, num_samples=4000, seed=2026)
    indices = list(sampler)
    assert len(indices) == 4000
    counts = Counter((records[index].split, records[index].label) for index in indices)
    for cell in (("train", 0), ("train", 1), ("itw_train", 0), ("itw_train", 1)):
        assert counts[cell] / 4000 == pytest.approx(0.25, abs=0.03)

    without_itw_spoof = [record for record in records if (record.split, record.label) != ("itw_train", 1)]
    with pytest.raises(ValueError):
        mixed_training_sampler(without_itw_spoof, num_samples=100, seed=2026)


def test_end_to_end_mixed_itw_training_and_evaluation(tmp_path, waveform):
    la_root = tmp_path / "la"
    protocols = la_root / "ASVspoof2019_LA_cm_protocols"
    protocols.mkdir(parents=True)
    time = np.arange(16000, dtype=np.float32) / 16000
    bona_clip = waveform[:16000]
    spoof_clip = (0.2 * np.sin(2 * np.pi * 880 * time)).astype(np.float32)

    for split, filename in PROTOCOLS.items():
        audio_dir = la_root / f"ASVspoof2019_LA_{split}" / "flac"
        audio_dir.mkdir(parents=True)
        lines = []
        n_pairs = 8 if split == "train" else 2
        for pair in range(n_pairs):
            speaker = f"{split}_s{pair % 2}"
            bona_id = f"{split}_g_{pair}"
            spoof_id = f"{split}_p_{pair}"
            attack = "A07" if pair % 2 == 0 else "A08"
            lines.append(f"{speaker} {bona_id} - - bonafide")
            lines.append(f"{speaker} {spoof_id} - {attack} spoof")
            sf.write(audio_dir / f"{bona_id}.flac", bona_clip, 16000)
            sf.write(audio_dir / f"{spoof_id}.flac", spoof_clip, 16000)
        (protocols / filename).write_text("\n".join(lines), encoding="utf-8")

    itw_root = tmp_path / "in_the_wild"
    itw_root.mkdir()
    meta_lines = ["file,speaker,label"]
    for spk in range(6):
        speaker = f"celeb_{spk}"
        bona_name = f"itw_{spk}_g.wav"
        spoof_name = f"itw_{spk}_p.wav"
        sf.write(itw_root / bona_name, bona_clip, 16000)
        sf.write(itw_root / spoof_name, spoof_clip, 16000)
        meta_lines.append(f"{bona_name},{speaker},bona-fide")
        meta_lines.append(f"{spoof_name},{speaker},spoof")
    (itw_root / "meta.csv").write_text("\n".join(meta_lines) + "\n", encoding="utf-8")

    mixed_config_path = Path(__file__).resolve().parents[1] / "config_mixed.yaml"
    config = load_config(mixed_config_path)
    assert config["dataset"]["in_the_wild_training"] is True
    assert config["paths"]["results_dir"] == "results/mixed"
    assert config["paths"]["reports_dir"] == "results/mixed/reports"
    for key in MODEL_MODES:
        assert config["paths"][f"{key}_checkpoint"].startswith("checkpoints/mixed/")
        assert config["paths"][f"{key}_history"].startswith("checkpoints/mixed/")

    results_dir = tmp_path / "results_mixed"
    config["dataset"].update(
        root=str(la_root),
        custom_phone_root=str(tmp_path / "no_custom"),
        in_the_wild_root=str(itw_root),
    )
    config["training"].update(device="cpu", num_workers=0, batch_size=8, epochs=1)
    config["evaluation"].update(batch_size=8, bootstrap_replicates=10)
    config["paths"].update(results_dir=str(results_dir), reports_dir=str(results_dir / "reports"))
    for key in MODEL_MODES:
        config["paths"].update({
            f"{key}_checkpoint": str(tmp_path / f"{key}.pt"),
            f"{key}_history": str(tmp_path / f"{key}_history.json"),
        })

    for mode in MODEL_MODES.values():
        train(config, mode)

    metrics = evaluate(config, "none", "cpu")
    saved = json.loads((results_dir / "metrics.json").read_text(encoding="utf-8"))
    assert saved == metrics
    assert saved["in_the_wild_training"] is True
    speakers = saved["in_the_wild_speakers"]
    assert set(speakers) == {"train", "dev", "test"}
    train_spk, dev_spk, test_spk = set(speakers["train"]), set(speakers["dev"]), set(speakers["test"])
    assert train_spk and dev_spk and test_spk
    assert not (train_spk & dev_spk)
    assert not (train_spk & test_spk)
    assert not (dev_spk & test_spk)
    assert train_spk | dev_spk | test_spk == {f"celeb_{i}" for i in range(6)}

    for stem in ("in_the_wild", "in_the_wild_telephony"):
        with (results_dir / "scores" / f"{stem}.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        csv_speakers = {row["speaker_id"] for row in rows}
        assert csv_speakers == test_spk
        assert not (csv_speakers & train_spk)
        assert not (csv_speakers & dev_spk)

    with (results_dir / "scores" / "dev_clean.csv").open(encoding="utf-8", newline="") as handle:
        dev_rows = list(csv.DictReader(handle))
    dev_ids = {row["utterance_id"] for row in dev_rows}
    dev_csv_speakers = {row["speaker_id"] for row in dev_rows}
    assert len(dev_rows) == 4
    assert dev_spk <= dev_csv_speakers
    assert not (dev_csv_speakers & train_spk)
    assert not (dev_csv_speakers & test_spk)

    cal_results = tmp_path / "results_cal_only"
    cal_config = json.loads(json.dumps(config))
    cal_config["paths"]["results_dir"] = str(cal_results)
    evaluate(cal_config, "none", "cpu", calibration_only=True)
    with (cal_results / "scores" / "dev_clean.csv").open(encoding="utf-8", newline="") as handle:
        cal_rows = list(csv.DictReader(handle))
    assert {row["utterance_id"] for row in cal_rows} == dev_ids

    mismatch_config = json.loads(json.dumps(config))
    mismatch_config["dataset"]["in_the_wild_training"] = False
    with pytest.raises(ValueError, match="in_the_wild_training"):
        evaluate(mismatch_config, "none", "cpu")

    missing_config = json.loads(json.dumps(config))
    missing_config["dataset"]["in_the_wild_root"] = str(tmp_path / "missing_itw")
    with pytest.raises(FileNotFoundError):
        train(missing_config, "clean")
    with pytest.raises(FileNotFoundError):
        evaluate(missing_config, "none", "cpu")


def test_ffmpeg_stereo_m4a_matches_wav_level(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if ffmpeg is None or ffprobe is None:
        pytest.skip("FFmpeg and FFprobe are required for the stereo M4A level test.")

    source_rate = 44100
    t = np.arange(source_rate, dtype=np.float32) / source_rate
    tone = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    stereo = np.stack([tone, tone], axis=1)
    wav_path = tmp_path / "stereo.wav"
    m4a_path = tmp_path / "stereo.m4a"
    sf.write(wav_path, stereo, source_rate, subtype="FLOAT")
    subprocess.run(
        [
            ffmpeg, "-y", "-nostdin", "-v", "error",
            "-i", str(wav_path), "-c:a", "aac", "-b:a", "192k", str(m4a_path),
        ],
        check=True,
    )

    wav_decoded = load_audio(wav_path, sample_rate=16000)
    m4a_decoded = load_audio(m4a_path, sample_rate=16000)
    assert m4a_decoded.dtype == np.float32 and m4a_decoded.ndim == 1
    wav_rms = float(np.sqrt(np.mean(wav_decoded[4000:12000] ** 2)))
    m4a_rms = float(np.sqrt(np.mean(m4a_decoded[4000:12000] ** 2)))
    assert m4a_rms / wav_rms == pytest.approx(1.0, rel=0.05)


def test_itw_split_keeps_large_speakers_out_of_dev() -> None:
    sizes = [300, 250, 200] + [20] * 60
    records = [
        AudioRecord(f"s{speaker:02d}", f"s{speaker:02d}_{clip}", "-", Path("unused.wav"), clip % 2, "in_the_wild")
        for speaker, size in enumerate(sizes) for clip in range(size)
    ]
    dev = split_in_the_wild(records, 2026)["dev"]
    limit = len(records) * 0.1 / 3
    assert max(sum(r.speaker_id == s for r in dev) for s in {r.speaker_id for r in dev}) <= limit


def test_load_mlaad_manifest_layout_ids_narrators_and_stray_files(tmp_path, waveform):
    assert load_mlaad_manifest(tmp_path / "missing_mlaad") == ()
    not_a_dir = tmp_path / "not_a_dir.txt"
    not_a_dir.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="not a directory"):
        load_mlaad_manifest(not_a_dir)

    clip = waveform[:16000]
    root = tmp_path / "mlaad"
    en_orig = root / "original" / "en"
    de_orig = root / "original" / "de"
    en_orig.mkdir(parents=True)
    de_orig.mkdir(parents=True)

    sf.write(en_orig / "dorothy_and_wizard_oz_01_f000006.wav", clip, 16000)
    sf.write(en_orig / "skyisland_30_baum_64kb_f000049.wav", clip, 16000)
    sf.write(en_orig / "jane_eyre_01_f000001.wav", clip, 16000)
    sf.write(en_orig / "northandsouth_02_f000002.wav", clip, 16000)
    sf.write(en_orig / "pink_fairy_book_03_f000003.wav", clip, 16000)
    sf.write(de_orig / "faust_01_f000001.wav", clip, 16000)
    sf.write(de_orig / "plain_german_clip.wav", clip, 16000)

    vibe_dir = root / "fake" / "en" / "Microsoft VibeVoice (1.5B)"
    xtts_en_dir = root / "fake" / "en" / "xtts_v2"
    xtts_de_dir = root / "fake" / "de" / "xtts_v2"
    for folder in (vibe_dir, xtts_en_dir, xtts_de_dir):
        folder.mkdir(parents=True)
        sf.write(folder / "dorothy_and_wizard_oz_01_f000006.wav", clip, 16000)

    # Stray files that must be ignored.
    (en_orig / "meta.csv").write_text("file\n", encoding="utf-8")
    (en_orig / "dorothy_and_wizard_oz_01_f000006.wav.bak").write_bytes(b"bak")
    (root / "fake" / "en" / "meta.csv").write_text("file\n", encoding="utf-8")
    (xtts_en_dir / "meta.csv").write_text("file\n", encoding="utf-8")
    (xtts_en_dir / "dorothy_and_wizard_oz_01_f000006.wav.backup").write_bytes(b"backup")
    (xtts_en_dir / "dorothy_and_wizard_oz_01_f000006.wav.bak").write_bytes(b"bak")
    (xtts_en_dir / "dorothy_and_wizard_oz_01_f000006.wav.swp").write_bytes(b"swp")

    records = load_mlaad_manifest(root)
    assert len(records) == 10
    assert all(record.split == "mlaad" for record in records)
    ids = [record.utterance_id for record in records]
    assert len(set(ids)) == 10
    by_id = {record.utterance_id: record for record in records}

    assert by_id["original/en/dorothy_and_wizard_oz_01_f000006.wav"].speaker_id == "en:judy_bieber"
    assert by_id["original/en/dorothy_and_wizard_oz_01_f000006.wav"].attack_id == "-"
    assert by_id["original/en/dorothy_and_wizard_oz_01_f000006.wav"].label == 0
    assert by_id["original/en/skyisland_30_baum_64kb_f000049.wav"].speaker_id == "en:judy_bieber"
    assert by_id["original/en/jane_eyre_01_f000001.wav"].speaker_id == "en:elizabeth_klett"
    assert by_id["original/en/northandsouth_02_f000002.wav"].speaker_id == "en:mary_ann"
    assert by_id["original/en/pink_fairy_book_03_f000003.wav"].speaker_id == "en:elliot_miller"
    assert by_id["original/de/faust_01_f000001.wav"].speaker_id == "de:faust"
    assert by_id["original/de/plain_german_clip.wav"].speaker_id == "de:plain_german_clip"

    vibe = by_id["fake/en/Microsoft VibeVoice (1.5B)/dorothy_and_wizard_oz_01_f000006.wav"]
    assert vibe.speaker_id == "en:Microsoft VibeVoice (1.5B)"
    assert vibe.attack_id == "Microsoft VibeVoice (1.5B)"
    assert vibe.label == 1

    xtts_en = by_id["fake/en/xtts_v2/dorothy_and_wizard_oz_01_f000006.wav"]
    xtts_de = by_id["fake/de/xtts_v2/dorothy_and_wizard_oz_01_f000006.wav"]
    assert xtts_en.speaker_id == "en:xtts_v2" and xtts_en.attack_id == "xtts_v2"
    assert xtts_de.speaker_id == "de:xtts_v2" and xtts_de.attack_id == "xtts_v2"

    bad_pattern = tmp_path / "mlaad_bad_pattern"
    (bad_pattern / "original" / "en").mkdir(parents=True)
    sf.write(bad_pattern / "original" / "en" / "no_chapter_digits.wav", clip, 16000)
    with pytest.raises(ValueError, match="does not match"):
        load_mlaad_manifest(bad_pattern)

    bad_book = tmp_path / "mlaad_bad_book"
    (bad_book / "original" / "en").mkdir(parents=True)
    sf.write(bad_book / "original" / "en" / "unknown_book_01_f000001.wav", clip, 16000)
    with pytest.raises(ValueError, match="Unknown English MLAAD book"):
        load_mlaad_manifest(bad_book)


def test_split_mlaad_families_xtts_determinism_order_and_german_unseen(tmp_path, waveform):
    records: list[AudioRecord] = []
    for narrator in ("elizabeth_klett", "elliot_miller", "mary_ann", "judy_bieber"):
        for idx in range(2):
            records.append(
                AudioRecord(
                    f"original/en/{narrator}_{idx:02d}_f000001.wav",
                    f"en:{narrator}",
                    "-",
                    Path(f"en_{narrator}_{idx}.wav"),
                    0,
                    "mlaad",
                )
            )

    en_tools = [
        "Parler-TTS Mini", "parler_tts_large",
        "suno_bark_small", "SUNO_BARK_v0",
        "Index-TTS-2", "index-tts-v1",
        "Nari Dia 1.6B", "nari dia v2",
        "Microsoft VibeVoice (1.5B)", "microsoft vibevoice 7B",
        "E2-TTS base", "F5-TTS v1",
        "OpenAudio-S1", "FishTTS-1.5",
        "minimax-01", "voxcpm-0.5b", "kitten-tts", "llasa-3b", "higgs-v2",
        "kokoro", "chatterbox", "orpheus", "cosyvoice", "matcha",
        "XTTS_v2", "viXTTS-1.0",
    ]
    for tool in en_tools:
        records.append(
            AudioRecord(f"fake/en/{tool}/clip.wav", f"en:{tool}", tool, Path(f"en_{tool}.wav"), 1, "mlaad")
        )

    for book in ("faust", "werther"):
        records.append(
            AudioRecord(f"original/de/{book}_01_f000001.wav", f"de:{book}", "-", Path(f"de_{book}.wav"), 0, "mlaad")
        )
    de_tools = ["parler_de", "F5-TTS-de", "FishTTS-de", "suno_bark_de", "kokoro", "xtts_v2", "german_only_tts"]
    for tool in de_tools:
        records.append(
            AudioRecord(f"fake/de/{tool}/clip.wav", f"de:{tool}", tool, Path(f"de_{tool}.wav"), 1, "mlaad")
        )

    for seed in (0, 1, 7, 42, 2026):
        splits = split_mlaad(records, seed=seed)
        assert set(splits) == {"train", "dev", "test", "test_de"}
        for part, part_records in splits.items():
            assert all(record.split == f"mlaad_{part}" for record in part_records)

        assert {r.speaker_id for r in splits["train"] if r.label == 0} == {"en:elizabeth_klett", "en:elliot_miller"}
        assert {r.speaker_id for r in splits["dev"] if r.label == 0} == {"en:mary_ann"}
        assert {r.speaker_id for r in splits["test"] if r.label == 0} == {"en:judy_bieber"}

        fam_by_part = {
            part: {mlaad_tool_family(r.attack_id) for r in splits[part] if r.label == 1}
            for part in ("train", "dev", "test")
        }
        assert not (fam_by_part["train"] & fam_by_part["dev"])
        assert not (fam_by_part["train"] & fam_by_part["test"])
        assert not (fam_by_part["dev"] & fam_by_part["test"])

        part_of_tool = {
            r.attack_id: part
            for part in ("train", "dev", "test")
            for r in splits[part]
            if r.label == 1
        }
        assert part_of_tool["Parler-TTS Mini"] == part_of_tool["parler_tts_large"]
        assert part_of_tool["E2-TTS base"] == part_of_tool["F5-TTS v1"]
        assert part_of_tool["OpenAudio-S1"] == part_of_tool["FishTTS-1.5"]
        assert part_of_tool["XTTS_v2"] == "test"
        assert part_of_tool["viXTTS-1.0"] == "test"

        de_genuine = [r for r in splits["test_de"] if r.label == 0]
        assert {r.speaker_id for r in de_genuine} == {"de:faust", "de:werther"}
        seen_en_families = fam_by_part["train"] | fam_by_part["dev"]
        de_spoof_tools = {r.attack_id for r in splits["test_de"] if r.label == 1}
        expected_de_spoof = {tool for tool in de_tools if mlaad_tool_family(tool) not in seen_en_families}
        assert de_spoof_tools == expected_de_spoof
        assert {"xtts_v2", "german_only_tts"} <= de_spoof_tools

    base = split_mlaad(records, seed=2026)
    assert split_mlaad(records, seed=2026) == base
    assert split_mlaad(list(reversed(records)), seed=2026) == base
    perm = np.random.default_rng(77).permutation(len(records))
    assert split_mlaad([records[int(i)] for i in perm], seed=2026) == base

    tool_counts = {
        part: len({r.attack_id for r in base[part] if r.label == 1})
        for part in ("train", "dev", "test")
    }
    assert sum(tool_counts.values()) == len(en_tools)
    assert tool_counts["train"] > tool_counts["test"] >= tool_counts["dev"] >= 1

    without_mary = [r for r in records if r.speaker_id != "en:mary_ann"]
    with pytest.raises(ValueError, match="lacks a class"):
        split_mlaad(without_mary, seed=2026)

    single_tool = [r for r in records if r.label == 0 or r.attack_id == "kokoro"]
    with pytest.raises(ValueError, match="lacks a class"):
        split_mlaad(single_tool, seed=2026)

    clip_path = tmp_path / "mlaad_clip.wav"
    sf.write(clip_path, waveform[:16000], 16000)
    config = load_config()
    for bad_split in ("mlaad_dev", "mlaad_test", "mlaad_test_de"):
        rec = AudioRecord("id", "en:judy_bieber", "-", clip_path, 0, bad_split)
        for cond in ("augmented", "rawboost"):
            with pytest.raises(ValueError):
                AudioDataset.from_config([rec], config, condition=cond, include_features=False)
    train_rec = AudioRecord("id", "en:elizabeth_klett", "-", clip_path, 0, "mlaad_train")
    for cond in ("augmented", "rawboost"):
        ds = AudioDataset.from_config([train_rec], config, condition=cond, include_features=False, include_waveform=True)
        assert ds[0]["waveform"].shape == (64000,)


def test_mixed_training_sampler_balances_six_cells():
    records = (
        [AudioRecord(f"ag_{i}", "as", "-", Path("a.flac"), 0, "train") for i in range(10)]
        + [AudioRecord(f"as_{i}", "as", "A01", Path("a.flac"), 1, "train") for i in range(90)]
        + [AudioRecord(f"ig_{i}", "is", "-", Path("i.wav"), 0, "itw_train") for i in range(60)]
        + [AudioRecord(f"is_{i}", "is", "-", Path("i.wav"), 1, "itw_train") for i in range(15)]
        + [AudioRecord(f"mg_{i}", "en:elizabeth_klett", "-", Path("m.wav"), 0, "mlaad_train") for i in range(40)]
        + [AudioRecord(f"ms_{i}", "en:kokoro", "kokoro", Path("m.wav"), 1, "mlaad_train") for i in range(120)]
    )
    sampler = mixed_training_sampler(records, num_samples=6000, seed=2026)
    indices = list(sampler)
    assert len(indices) == 6000
    counts = Counter((records[index].split, records[index].label) for index in indices)
    for split in ("train", "itw_train", "mlaad_train"):
        for label in (0, 1):
            assert counts[(split, label)] / 6000 == pytest.approx(1.0 / 6.0, abs=0.025)

    without_mlaad_spoof = [record for record in records if (record.split, record.label) != ("mlaad_train", 1)]
    with pytest.raises(ValueError):
        mixed_training_sampler(without_mlaad_spoof, num_samples=100, seed=2026)

    with_test_record = [*records, AudioRecord("bad", "en:judy_bieber", "-", Path("m.wav"), 0, "mlaad_test")]
    with pytest.raises(ValueError):
        mixed_training_sampler(with_test_record, num_samples=100, seed=2026)


def test_end_to_end_modern_itw_and_mlaad_training_and_evaluation(tmp_path, waveform):
    la_root = tmp_path / "la"
    protocols = la_root / "ASVspoof2019_LA_cm_protocols"
    protocols.mkdir(parents=True)
    time = np.arange(16000, dtype=np.float32) / 16000
    bona_clip = waveform[:16000]
    spoof_clip = (0.2 * np.sin(2 * np.pi * 880 * time)).astype(np.float32)

    for split, filename in PROTOCOLS.items():
        audio_dir = la_root / f"ASVspoof2019_LA_{split}" / "flac"
        audio_dir.mkdir(parents=True)
        lines = []
        n_pairs = 8 if split == "train" else 2
        for pair in range(n_pairs):
            speaker = f"{split}_s{pair % 2}"
            bona_id = f"{split}_g_{pair}"
            spoof_id = f"{split}_p_{pair}"
            attack = "A07" if pair % 2 == 0 else "A08"
            lines.append(f"{speaker} {bona_id} - - bonafide")
            lines.append(f"{speaker} {spoof_id} - {attack} spoof")
            sf.write(audio_dir / f"{bona_id}.flac", bona_clip, 16000)
            sf.write(audio_dir / f"{spoof_id}.flac", spoof_clip, 16000)
        (protocols / filename).write_text("\n".join(lines), encoding="utf-8")

    itw_root = tmp_path / "in_the_wild"
    itw_root.mkdir()
    meta_lines = ["file,speaker,label"]
    for spk in range(6):
        speaker = f"celeb_{spk}"
        bona_name = f"itw_{spk}_g.wav"
        spoof_name = f"itw_{spk}_p.wav"
        sf.write(itw_root / bona_name, bona_clip, 16000)
        sf.write(itw_root / spoof_name, spoof_clip, 16000)
        meta_lines.append(f"{bona_name},{speaker},bona-fide")
        meta_lines.append(f"{spoof_name},{speaker},spoof")
    (itw_root / "meta.csv").write_text("\n".join(meta_lines) + "\n", encoding="utf-8")

    mlaad_root = tmp_path / "mlaad_tiny"
    (mlaad_root / "original" / "en").mkdir(parents=True)
    (mlaad_root / "original" / "de").mkdir(parents=True)
    for fname in (
        "jane_eyre_01_f000001.wav",
        "pink_fairy_book_01_f000001.wav",
        "northandsouth_01_f000001.wav",
        "skyisland_01_f000001.wav",
    ):
        sf.write(mlaad_root / "original" / "en" / fname, bona_clip, 16000)
    for fname in ("faust_01_f000001.wav", "werther_01_f000001.wav"):
        sf.write(mlaad_root / "original" / "de" / fname, bona_clip, 16000)
    for tool in ("e2-tts", "f5-tts", "parler_mini", "kokoro", "xtts_v2"):
        folder = mlaad_root / "fake" / "en" / tool
        folder.mkdir(parents=True)
        sf.write(folder / "clip.wav", spoof_clip, 16000)
    for tool in ("f5-tts", "xtts_v2", "unseen_de_tool"):
        folder = mlaad_root / "fake" / "de" / tool
        folder.mkdir(parents=True)
        sf.write(folder / "clip.wav", spoof_clip, 16000)

    base_config = load_config()
    assert base_config["dataset"]["mlaad_root"] == "data/mlaad_tiny"
    assert base_config["dataset"]["mlaad_training"] is False

    modern_config_path = Path(__file__).resolve().parents[1] / "config_modern.yaml"
    config = load_config(modern_config_path)
    assert config["dataset"]["in_the_wild_training"] is True
    assert config["dataset"]["mlaad_training"] is True
    assert config["dataset"]["mlaad_root"] == "data/mlaad_tiny"
    assert config["paths"]["results_dir"] == "results/modern"
    assert config["paths"]["reports_dir"] == "results/modern/reports"
    for key in MODEL_MODES:
        assert config["paths"][f"{key}_checkpoint"].startswith("checkpoints/modern/")
        assert config["paths"][f"{key}_history"].startswith("checkpoints/modern/")

    results_dir = tmp_path / "results_modern"
    config["dataset"].update(
        root=str(la_root),
        custom_phone_root=str(tmp_path / "no_custom"),
        in_the_wild_root=str(itw_root),
        mlaad_root=str(mlaad_root),
    )
    config["training"].update(device="cpu", num_workers=0, batch_size=8, epochs=1)
    config["evaluation"].update(batch_size=8, bootstrap_replicates=10)
    config["paths"].update(results_dir=str(results_dir), reports_dir=str(results_dir / "reports"))
    for key in MODEL_MODES:
        config["paths"].update({
            f"{key}_checkpoint": str(tmp_path / f"{key}.pt"),
            f"{key}_history": str(tmp_path / f"{key}_history.json"),
        })

    for mode in MODEL_MODES.values():
        train(config, mode)

    metrics = evaluate(config, "none", "cpu")
    saved = json.loads((results_dir / "metrics.json").read_text(encoding="utf-8"))
    assert saved == metrics
    assert saved["in_the_wild_training"] is True
    assert saved["mlaad_training"] is True
    assert set(saved["mlaad_tools"]) == {"train", "dev", "test", "test_de"}
    assert saved["mlaad_tools"]["test"] == ["xtts_v2"]
    assert saved["mlaad_tools"]["test_de"] == ["unseen_de_tool", "xtts_v2"]
    assert "f5-tts" not in saved["mlaad_tools"]["test_de"]
    assert saved["mlaad_narrators"] == {
        "train": ["elizabeth_klett", "elliot_miller"],
        "dev": ["mary_ann"],
        "test": ["judy_bieber"],
    }

    for stem in ("mlaad", "mlaad_telephony"):
        with (results_dir / "scores" / f"{stem}.csv").open(encoding="utf-8", newline="") as handle:
            mlaad_rows = list(csv.DictReader(handle))
        assert {row["speaker_id"] for row in mlaad_rows} == {"en:judy_bieber", "en:xtts_v2"}

    with (results_dir / "scores" / "mlaad_de.csv").open(encoding="utf-8", newline="") as handle:
        de_rows = list(csv.DictReader(handle))
    assert len(de_rows) == 4
    assert {row["attack_id"] for row in de_rows if row["label"] == "1"} == {"unseen_de_tool", "xtts_v2"}

    with (results_dir / "scores" / "dev_clean.csv").open(encoding="utf-8", newline="") as handle:
        dev_rows = list(csv.DictReader(handle))
    dev_ids = {row["utterance_id"] for row in dev_rows}
    assert len(dev_rows) == 6
    assert "original/en/northandsouth_01_f000001.wav" in dev_ids
    assert "original/en/skyisland_01_f000001.wav" not in dev_ids
    assert "fake/en/xtts_v2/clip.wav" not in dev_ids

    with (results_dir / "summary_table.csv").open(encoding="utf-8", newline="") as handle:
        summary_conditions = {row["condition"] for row in csv.DictReader(handle)}
    assert {"mlaad", "mlaad_telephony", "mlaad_de"} <= summary_conditions

    with (results_dir / "per_attack.csv").open(encoding="utf-8", newline="") as handle:
        per_attack_rows = list(csv.DictReader(handle))
    mlaad_pa = [row for row in per_attack_rows if row["condition"] == "mlaad"]
    mlaad_de_pa = [row for row in per_attack_rows if row["condition"] == "mlaad_de"]
    assert len(mlaad_pa) == 3 and {row["attack_id"] for row in mlaad_pa} == {"xtts_v2"}
    assert len(mlaad_de_pa) == 6 and {row["attack_id"] for row in mlaad_de_pa} == {"unseen_de_tool", "xtts_v2"}
    assert not any(row["condition"] == "mlaad_telephony" for row in per_attack_rows)

    assert set(saved["hypotheses"]["in_the_wild"]["effects"]) == {
        "model_a_minus_model_b", "model_a_minus_model_c", "model_b_minus_model_c",
    }

    cal_results = tmp_path / "results_modern_cal_only"
    cal_config = json.loads(json.dumps(config))
    cal_config["paths"]["results_dir"] = str(cal_results)
    evaluate(cal_config, "none", "cpu", calibration_only=True)
    with (cal_results / "scores" / "dev_clean.csv").open(encoding="utf-8", newline="") as handle:
        cal_ids = {row["utterance_id"] for row in csv.DictReader(handle)}
    assert cal_ids == dev_ids

    no_itw_config = json.loads(json.dumps(config))
    no_itw_config["dataset"]["in_the_wild_training"] = False
    with pytest.raises(ValueError, match="in_the_wild_training"):
        train(no_itw_config, "clean")
    with pytest.raises(ValueError, match="in_the_wild_training"):
        evaluate(no_itw_config, "none", "cpu")

    mismatch_config = json.loads(json.dumps(config))
    mismatch_config["dataset"]["mlaad_training"] = False
    with pytest.raises(ValueError, match="mlaad_training"):
        evaluate(mismatch_config, "none", "cpu")

    missing_mlaad = json.loads(json.dumps(config))
    missing_mlaad["dataset"]["mlaad_root"] = str(tmp_path / "missing_mlaad")
    with pytest.raises(FileNotFoundError):
        train(missing_mlaad, "clean")
    with pytest.raises(FileNotFoundError):
        evaluate(missing_mlaad, "none", "cpu")


def test_noise_floor_hides_digital_silence_and_is_off_by_default(waveform) -> None:
    config = load_config()
    assert WaveformPreprocessor.from_config(config).noise_floor_db is None
    config["audio"]["noise_floor_db"] = -45.0
    preprocessor = WaveformPreprocessor.from_config(config)
    speech = waveform[:16000]
    gap = np.zeros(4000, dtype=np.float32)
    padded = np.concatenate([gap, speech, gap, speech, gap])
    first = preprocessor(padded, rng=np.random.default_rng(1))
    np.testing.assert_array_equal(first, preprocessor(padded, rng=np.random.default_rng(1)))
    np.testing.assert_array_equal(first, preprocessor(padded[4000:-4000], rng=np.random.default_rng(1)))
    frames = first[: len(first) // 160 * 160].reshape(-1, 160)
    assert np.abs(frames).max(axis=1).min() > 0
    assert np.isfinite(preprocessor(np.zeros(8000, dtype=np.float32))).all()


def test_lcnn_lstm_output_shape_and_finite_gradients():
    model = LCNNLSTM(dropout=0.7, n_bins=60)
    assert sum(param.numel() for param in model.parameters()) == 270241
    for frames in (64, 111):
        model.zero_grad(set_to_none=True)
        batch = torch.randn(2, 1, 60, frames)
        logits = model(batch)
        assert logits.shape == (2,)
        assert torch.isfinite(logits).all()
        nn.BCEWithLogitsLoss()(logits, torch.tensor([0.0, 1.0])).backward()
        assert all(param.grad is not None and torch.isfinite(param.grad).all() for param in model.parameters())

    repo_root = Path(__file__).resolve().parents[1]
    assert isinstance(build_model(load_config(repo_root / "config_lcnn_lab.yaml")), LCNNLSTM)
    assert isinstance(build_model(load_config()), ForensicAudioCNN)


def test_legacy_checkpoint_without_architecture_loads(tmp_path):
    config = load_config()
    assert "architecture" not in config["model"]
    original = ForensicAudioCNN.from_config(config).eval()
    checkpoint_path = tmp_path / "legacy_cnn.pt"
    torch.save(
        {
            "format_version": 1,
            "mode": "clean",
            "epoch": 3,
            "config": config,
            "model_state_dict": original.state_dict(),
        },
        checkpoint_path,
    )
    loaded, checkpoint = load_cnn_checkpoint(checkpoint_path, "cpu")
    assert isinstance(loaded, ForensicAudioCNN)
    assert checkpoint["epoch"] == 3
    for key, tensor in original.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], tensor)


def test_deltas_direct_formula_and_default_features_bit_identical(waveform):
    def direct_delta(values: np.ndarray) -> np.ndarray:
        bins, frames = values.shape
        out = np.zeros((bins, frames), dtype=np.float64)
        for t in range(frames):
            total = np.zeros(bins, dtype=np.float64)
            for offset in (1, 2):
                total += offset * (values[:, min(t + offset, frames - 1)] - values[:, max(t - offset, 0)])
            out[:, t] = total / 10.0
        return out

    small = np.array(
        [[1.0, 2.0, 4.0, 7.0, 11.0, 16.0, 22.0], [0.5, -0.5, 0.25, 1.5, -2.0, 3.0, 0.0]],
        dtype=np.float32,
    )
    np.testing.assert_allclose(_delta(small), direct_delta(small.astype(np.float64)), atol=1e-12, rtol=1e-12)

    clip = waveform[:8000]
    cfg_static = load_config()
    cfg_static["features"].update(win_length=320, hop_length=160, n_fft=512, n_linear_filters=20, n_lfcc=20)
    static = FeatureExtractor.from_config(cfg_static)(clip)
    assert static.shape == (1, 20, 49)

    cfg_delta = json.loads(json.dumps(cfg_static))
    cfg_delta["features"]["deltas"] = True
    with_deltas = FeatureExtractor.from_config(cfg_delta)(clip)
    assert with_deltas.shape == (1, 60, 49)
    assert with_deltas.dtype == np.float32 and np.isfinite(with_deltas).all()
    np.testing.assert_array_equal(with_deltas[0, :20], static[0])
    expected_d1 = direct_delta(static[0].astype(np.float64))
    expected_d2 = direct_delta(expected_d1)
    np.testing.assert_allclose(with_deltas[0, 20:40], expected_d1.astype(np.float32), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(with_deltas[0, 40:60], expected_d2.astype(np.float32), atol=1e-5, rtol=1e-5)

    default_cfg = load_config()
    assert "deltas" not in default_cfg["features"]
    extractor = FeatureExtractor.from_config(default_cfg)
    actual = extractor(clip)
    power = extractor.power_spectrogram(clip)
    energies = np.einsum("bf,ft->bt", extractor.filterbank, power)
    expected = fft.dct(
        np.log(np.maximum(energies, extractor.log_floor)), type=2, axis=0, norm="ortho"
    )[: extractor.n_lfcc]
    expected = np.ascontiguousarray(expected[None, :, :], dtype=np.float32)
    np.testing.assert_array_equal(actual, expected)

    explicit_false = load_config()
    explicit_false["features"]["deltas"] = False
    np.testing.assert_array_equal(FeatureExtractor.from_config(explicit_false)(clip), actual)


def test_random_crop_changes_by_epoch_for_train_splits_only(tmp_path):
    ramp = np.linspace(-0.5, 0.5, 24000, dtype=np.float32)
    clip_path = tmp_path / "ramp.wav"
    sf.write(clip_path, ramp, 16000, subtype="FLOAT")

    config = load_config()
    config["audio"]["duration_seconds"] = 0.5
    config["audio"]["crop"] = "center"
    config["training"]["random_crop"] = True

    for split in ("train", "itw_train", "mlaad_train"):
        record = AudioRecord("utt_0", "spk_0", "-", clip_path, 0, split)
        dataset = AudioDataset.from_config(
            [record], config, condition="clean", include_features=False, include_waveform=True
        )
        crops = []
        for epoch in range(1, 5):
            dataset.set_epoch(epoch)
            crops.append(dataset[0]["waveform"])
        dataset.set_epoch(1)
        assert torch.equal(crops[0], dataset[0]["waveform"])
        assert not all(torch.equal(crops[0], other) for other in crops[1:])

    for split in ("dev", "eval", "itw_dev", "mlaad_test"):
        record = AudioRecord("utt_0", "spk_0", "-", clip_path, 0, split)
        dataset = AudioDataset.from_config(
            [record], config, condition="clean", include_features=False, include_waveform=True
        )
        dataset.set_epoch(1)
        first = dataset[0]["waveform"]
        dataset.set_epoch(2)
        second = dataset[0]["waveform"]
        assert torch.equal(first, second)
        np.testing.assert_allclose(first.numpy(), ramp[8000:16000], atol=1e-6)

    default_cfg = load_config()
    default_cfg["audio"]["duration_seconds"] = 0.5
    default_cfg["audio"]["crop"] = "center"
    train_rec = AudioRecord("utt_0", "spk_0", "-", clip_path, 0, "train")
    default_ds = AudioDataset.from_config(
        [train_rec], default_cfg, condition="clean", include_features=False, include_waveform=True
    )
    default_ds.set_epoch(1)
    first = default_ds[0]["waveform"]
    default_ds.set_epoch(2)
    assert torch.equal(first, default_ds[0]["waveform"])
    np.testing.assert_allclose(first.numpy(), ramp[8000:16000], atol=1e-6)


def test_lr_halve_every_records_expected_learning_rates(tmp_path, small_protocols):
    config = load_config()
    config["dataset"]["root"] = str(tmp_path)
    config["audio"]["duration_seconds"] = 0.5
    config["model"]["channels"] = [4, 4, 4, 4]
    config["training"].update(
        device="cpu", num_workers=0, batch_size=3, epochs=5, learning_rate=0.004, lr_halve_every=2
    )
    config["paths"].update(
        model_a_checkpoint=str(tmp_path / "lr_a.pt"),
        model_a_history=str(tmp_path / "lr_a.json"),
    )
    rows = train(config, "clean")
    assert [row["learning_rate"] for row in rows] == pytest.approx([0.004, 0.004, 0.002, 0.002, 0.001])

    config["training"].pop("lr_halve_every")
    config["training"]["epochs"] = 2
    rows_const = train(config, "clean")
    assert [row["learning_rate"] for row in rows_const] == pytest.approx([0.004, 0.004])


def test_ema_checkpoint_reloads_strictly_and_differs_from_raw_weights(tmp_path, small_protocols):
    base_config = load_config()
    base_config["dataset"]["root"] = str(tmp_path)
    base_config["audio"]["duration_seconds"] = 0.5
    base_config["features"].update(
        win_length=320, hop_length=160, n_fft=512, n_linear_filters=20, n_lfcc=20, deltas=True
    )
    base_config["model"] = {"architecture": "lcnn_lstm", "dropout": 0.1}
    base_config["training"].update(
        device="cpu",
        num_workers=0,
        batch_size=3,
        epochs=2,
        learning_rate=0.01,
        selection_start_epoch=2,
    )

    raw_config = json.loads(json.dumps(base_config))
    raw_ckpt = tmp_path / "raw.pt"
    raw_config["paths"].update(model_a_checkpoint=str(raw_ckpt), model_a_history=str(tmp_path / "raw.json"))
    train(raw_config, "clean")

    ema_config = json.loads(json.dumps(base_config))
    ema_config["training"]["ema_decay"] = 0.9
    ema_ckpt = tmp_path / "ema.pt"
    ema_config["paths"].update(model_a_checkpoint=str(ema_ckpt), model_a_history=str(tmp_path / "ema.json"))
    train(ema_config, "clean")

    raw_sd = torch.load(raw_ckpt, map_location="cpu", weights_only=True)["model_state_dict"]
    ema_sd = torch.load(ema_ckpt, map_location="cpu", weights_only=True)["model_state_dict"]
    assert not any(key.startswith("module.") for key in ema_sd)
    assert "n_averaged" not in ema_sd
    assert set(ema_sd) == set(raw_sd)
    assert any(not torch.equal(raw_sd[key], ema_sd[key]) for key in raw_sd if raw_sd[key].is_floating_point())
    tracked = [tensor for key, tensor in ema_sd.items() if key.endswith("num_batches_tracked")]
    assert tracked and all(tensor.dtype == torch.int64 and int(tensor.item()) > 0 for tensor in tracked)

    loaded, _ = load_cnn_checkpoint(ema_ckpt, "cpu")
    assert isinstance(loaded, LCNNLSTM)


def test_selection_start_epoch_rule(tmp_path, small_protocols, monkeypatch):
    def run_case(epochs: int, selection_start: int, dev_eers: list[float]) -> tuple[list[dict], int]:
        eer_iter = iter(dev_eers)

        def fake_run_epoch(model, loader, criterion, device, scaler, optimizer=None, ema_model=None):
            if optimizer is not None:
                return {"loss": 0.5, "auc": 0.5, "eer_percent": 50.0}
            eer = next(eer_iter)
            return {"loss": 0.5, "auc": 1.0 - eer / 100.0, "eer_percent": eer}

        monkeypatch.setattr("src.train._run_epoch", fake_run_epoch)
        config = load_config()
        config["dataset"]["root"] = str(tmp_path)
        config["audio"]["duration_seconds"] = 0.5
        config["model"]["channels"] = [4, 4, 4, 4]
        config["training"].update(
            device="cpu", num_workers=0, batch_size=3, epochs=epochs, selection_start_epoch=selection_start
        )
        ckpt_path = tmp_path / f"sel_{epochs}_{selection_start}.pt"
        config["paths"].update(
            model_a_checkpoint=str(ckpt_path),
            model_a_history=str(tmp_path / f"sel_{epochs}_{selection_start}.json"),
        )
        rows = train(config, "clean")
        _, ckpt = load_cnn_checkpoint(ckpt_path, "cpu")
        return rows, ckpt["epoch"]

    rows_normal, selected_normal = run_case(epochs=4, selection_start=3, dev_eers=[0.0, 1.0, 20.0, 10.0])
    assert len(rows_normal) == 4
    assert selected_normal == 4

    rows_short, selected_short = run_case(epochs=2, selection_start=11, dev_eers=[0.0, 30.0])
    assert len(rows_short) == 2
    assert selected_short == 2


def test_mp3_augmentation_length_determinism_finiteness_and_missing_support(waveform, monkeypatch):
    repo_root = Path(__file__).resolve().parents[1]
    lcnn_cfg = load_config(repo_root / "config_lcnn_lab.yaml")

    monkeypatch.setattr("src.degradations.sf.available_formats", lambda: {"WAV": "WAV"})
    with pytest.raises(RuntimeError, match="MP3"):
        WaveformPreprocessor.from_config(lcnn_cfg)
    monkeypatch.undo()

    if "MP3" not in sf.available_formats():
        pytest.skip("libsndfile lacks MP3 support in this environment.")

    for length in (16000, 12345):
        clip = waveform[:length]
        coded = mp3_codec(clip, 16000, compression_level=0.6)
        assert coded.shape == clip.shape
        assert coded.dtype == np.float32
        assert np.isfinite(coded).all()

    loud = (waveform[:16000] * 10.0).astype(np.float32)
    loud_coded = mp3_codec(loud, 16000, compression_level=0.3)
    assert loud_coded.shape == loud.shape and loud_coded.dtype == np.float32 and np.isfinite(loud_coded).all()
    assert float(np.max(np.abs(loud_coded))) > 1.5

    aug = dict(lcnn_cfg["augmentation"], probability=1.0, conditions=["mp3"])
    channel = ChannelDegradation(16000, lcnn_cfg["degradations"], aug)
    first = channel.apply(waveform[:16000], "augmented", np.random.default_rng(12))
    second = channel.apply(waveform[:16000], "augmented", np.random.default_rng(12))
    assert first.shape == (16000,) and first.dtype == np.float32 and np.isfinite(first).all()
    np.testing.assert_array_equal(first, second)


def test_mlaad_drop_heldout_narrators(caplog):
    records: list[AudioRecord] = []
    for narrator, book in (
        ("elizabeth_klett", "jane_eyre"),
        ("elliot_miller", "pink_fairy_book"),
        ("mary_ann", "northandsouth"),
        ("judy_bieber", "skyisland"),
    ):
        records.append(
            AudioRecord(
                f"original/en/{book}_01_f000001.wav",
                f"en:{narrator}",
                "-",
                Path(f"{book}_01_f000001.wav"),
                0,
                "mlaad",
            )
        )

    clip_names = (
        "jane_eyre_01_f000001.wav",
        "northandsouth_01_f000001.wav",
        "skyisland_01_f000001.wav",
        "unknown_book_01_f000001.wav",
        "plain_clip.wav",
    )
    for tool in ("e2-tts", "f5-tts", "parler_mini", "kokoro", "chatterbox", "xtts_v2"):
        for clip_name in clip_names:
            records.append(
                AudioRecord(
                    f"fake/en/{tool}/{clip_name}",
                    f"en:{tool}",
                    tool,
                    Path(f"fake/en/{tool}/{clip_name}"),
                    1,
                    "mlaad",
                )
            )
    records.append(
        AudioRecord("original/de/faust_01_f000001.wav", "de:faust", "-", Path("faust_01_f000001.wav"), 0, "mlaad")
    )
    records.append(
        AudioRecord("fake/de/xtts_v2/clip.wav", "de:xtts_v2", "xtts_v2", Path("clip.wav"), 1, "mlaad")
    )

    base = split_mlaad(records, seed=2026)
    with caplog.at_level(logging.INFO):
        filtered = split_mlaad(records, seed=2026, drop_heldout_narrators=True)

    assert filtered["test"] == base["test"]
    assert filtered["test_de"] == base["test_de"]
    assert [r for r in filtered["train"] if r.label == 0] == [r for r in base["train"] if r.label == 0]
    assert [r for r in filtered["dev"] if r.label == 0] == [r for r in base["dev"] if r.label == 0]

    train_spoof_stems = {r.path.stem for r in filtered["train"] if r.label == 1}
    dev_spoof_stems = {r.path.stem for r in filtered["dev"] if r.label == 1}
    assert train_spoof_stems == {"jane_eyre_01_f000001", "unknown_book_01_f000001", "plain_clip"}
    assert dev_spoof_stems == {
        "jane_eyre_01_f000001",
        "northandsouth_01_f000001",
        "unknown_book_01_f000001",
        "plain_clip",
    }
    assert any("dropped" in message.lower() for message in caplog.messages)


def test_training_signature_covers_new_keys_and_defaults():
    legacy = load_config()
    explicit = json.loads(json.dumps(legacy))
    explicit["model"]["architecture"] = "cnn"
    explicit["training"].update(
        random_crop=False, lr_halve_every=None, ema_decay=None, selection_start_epoch=1
    )
    explicit["dataset"]["mlaad_drop_heldout_narrators"] = False
    assert _training_signature(legacy) == _training_signature(explicit)

    mutations = (
        ("model", "architecture", "lcnn_lstm"),
        ("training", "random_crop", True),
        ("training", "lr_halve_every", 10),
        ("training", "ema_decay", 0.999),
        ("training", "selection_start_epoch", 11),
        ("dataset", "mlaad_drop_heldout_narrators", True),
    )
    for section, key, value in mutations:
        variant = json.loads(json.dumps(legacy))
        variant[section][key] = value
        assert _training_signature(variant) != _training_signature(legacy)


def test_end_to_end_lcnn_config_run(tmp_path, waveform):
    from app import AudioComparison

    repo_root = Path(__file__).resolve().parents[1]
    lab_cfg = load_config(repo_root / "config_lcnn_lab.yaml")
    modern_cfg = load_config(repo_root / "config_lcnn_modern.yaml")

    for cfg, prefix, results_prefix, itw_flag, mlaad_flag in (
        (lab_cfg, "checkpoints/lcnn_lab/", "results/lcnn_lab", False, False),
        (modern_cfg, "checkpoints/lcnn_modern/", "results/lcnn_modern", True, True),
    ):
        assert cfg["dataset"]["in_the_wild_training"] is itw_flag
        assert cfg["dataset"]["mlaad_training"] is mlaad_flag
        assert cfg["audio"]["duration_seconds"] == 6.0
        assert cfg["audio"]["pad"] == "repeat"
        assert cfg["audio"]["noise_floor_db"] == -45.0
        assert cfg["features"]["win_length"] == 320
        assert cfg["features"]["hop_length"] == 160
        assert cfg["features"]["n_fft"] == 512
        assert cfg["features"]["n_linear_filters"] == 20
        assert cfg["features"]["n_lfcc"] == 20
        assert cfg["features"]["deltas"] is True
        assert cfg["model"] == {"architecture": "lcnn_lstm", "dropout": 0.7}
        assert "mp3" in cfg["augmentation"]["conditions"]
        assert cfg["augmentation"]["mp3_compression_levels"]
        assert "mp3" not in cfg["evaluation"]["conditions"]
        assert cfg["training"]["epochs"] == 30
        assert cfg["training"]["batch_size"] == 64
        assert cfg["training"]["learning_rate"] == pytest.approx(0.0003)
        assert cfg["training"]["weight_decay"] == pytest.approx(0.0001)
        assert cfg["training"]["random_crop"] is True
        assert cfg["training"]["lr_halve_every"] == 10
        assert cfg["training"]["ema_decay"] == pytest.approx(0.999)
        assert cfg["training"]["selection_start_epoch"] == 11
        assert cfg["paths"]["results_dir"] == results_prefix
        assert cfg["paths"]["reports_dir"] == f"{results_prefix}/reports"
        for key in MODEL_MODES:
            assert cfg["paths"][f"{key}_checkpoint"].startswith(prefix)
            assert cfg["paths"][f"{key}_history"].startswith(prefix)
    assert modern_cfg["dataset"]["mlaad_drop_heldout_narrators"] is True

    la_root = tmp_path / "la"
    protocols = la_root / "ASVspoof2019_LA_cm_protocols"
    protocols.mkdir(parents=True)
    time = np.arange(9600, dtype=np.float32) / 16000
    bona_clip = waveform[:9600]
    spoof_clip = (0.2 * np.sin(2 * np.pi * 880 * time)).astype(np.float32)
    sample_audio = None
    for split, filename in PROTOCOLS.items():
        audio_dir = la_root / f"ASVspoof2019_LA_{split}" / "flac"
        audio_dir.mkdir(parents=True)
        lines = []
        trials = (
            (f"{split}_s0", f"{split}_0", "-", "bonafide", bona_clip),
            (f"{split}_s0", f"{split}_1", "A07", "spoof", spoof_clip),
            (f"{split}_s1", f"{split}_2", "-", "bonafide", bona_clip),
            (f"{split}_s1", f"{split}_3", "A08", "spoof", spoof_clip),
        )
        for speaker, utt, attack, label, samples in trials:
            lines.append(f"{speaker} {utt} - {attack} {label}")
            clip_file = audio_dir / f"{utt}.flac"
            sf.write(clip_file, samples, 16000)
            if sample_audio is None:
                sample_audio = clip_file
        (protocols / filename).write_text("\n".join(lines), encoding="utf-8")

    config = json.loads(json.dumps(lab_cfg))
    if "MP3" not in sf.available_formats():
        config["augmentation"]["conditions"] = [
            cond for cond in config["augmentation"]["conditions"] if cond != "mp3"
        ]
    results_dir = tmp_path / "results_lcnn"
    config["dataset"].update(
        root=str(la_root),
        custom_phone_root=str(tmp_path / "no_custom"),
        in_the_wild_root=str(tmp_path / "no_itw"),
    )
    config["audio"]["duration_seconds"] = 0.5
    config["training"].update(device="cpu", num_workers=0, batch_size=4, epochs=2)
    config["evaluation"].update(batch_size=4, bootstrap_replicates=10)
    config["paths"].update(results_dir=str(results_dir), reports_dir=str(results_dir / "reports"))
    for key in MODEL_MODES:
        config["paths"].update({
            f"{key}_checkpoint": str(tmp_path / f"{key}.pt"),
            f"{key}_history": str(tmp_path / f"{key}_history.json"),
        })

    for key, mode in MODEL_MODES.items():
        rows = train(config, mode)
        assert len(rows) == 2
        assert all("learning_rate" in row for row in rows)
        model, ckpt = load_cnn_checkpoint(config["paths"][f"{key}_checkpoint"], "cpu")
        assert isinstance(model, LCNNLSTM)
        assert ckpt["epoch"] == 2

    metrics = evaluate(config, "none", "cpu")
    assert (results_dir / "metrics.json").is_file()
    assert (results_dir / "calibration.json").is_file()
    assert (results_dir / "summary_table.csv").is_file()
    assert (results_dir / "per_attack.csv").is_file()
    assert set(metrics["calibration"]) == set(MODEL_MODES)

    rows, _, reports = AudioComparison(config, "cpu").analyze(sample_audio, simulate=False)
    assert len(rows) == 4 and len(reports) == 6
    md_report, json_report = examine_audio(
        sample_audio,
        config["paths"]["model_a_checkpoint"],
        metrics["calibration"]["model_a"],
        tmp_path / "single_report",
        device="cpu",
    )
    assert md_report.is_file() and json_report.is_file()
