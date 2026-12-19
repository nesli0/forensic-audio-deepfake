"""Exercise the pipeline with generated recordings and local test checkpoints."""

import hashlib
import json
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pytest
import soundfile as sf
import torch
from torch import nn

from src.baseline import AASISTBaseline
from src.dataset import (
    PROTOCOLS,
    AudioDataset,
    AudioRecord,
    bce_pos_weight,
    load_asvspoof_manifests,
    select_training_records,
)
from src.degradations import (
    add_noise,
    full_telephony,
    mulaw_codec,
    short_clip,
    telephone_bandpass,
)
from src.evaluate import (
    calibration_cost,
    error_rates,
    evaluate,
    fit_lr_calibration,
    summarize_scores,
)
from src.evaluate import test_hypotheses as compute_hypothesis_intervals
from src.features import FeatureExtractor, WaveformPreprocessor, load_config
from src.forensic_report import examine_audio, file_sha256, likelihood_ratio
from src.models import ForensicAudioCNN, load_cnn_checkpoint
from src.train import _dev_feature_loader, train
from src.window_analysis import load_models_and_metadata, pilot_records, run_independent_check, score_methods, window_starts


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
    config = load_config()
    prepared = WaveformPreprocessor.from_config(config)(waveform, condition="short_2s")
    assert prepared.shape == (64000,)
    np.testing.assert_array_equal(prepared[:32000], waveform[16000:48000])
    assert not prepared[32000:].any()
    phone = full_telephony(waveform, rng=np.random.default_rng(9))
    assert phone.shape == waveform.shape and not np.array_equal(phone, waveform)
    np.testing.assert_array_equal(phone, full_telephony(waveform, rng=np.random.default_rng(9)))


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
    dev_file = small_protocols / PROTOCOLS["dev"]
    dev_file.write_text(dev_file.read_text().replace("speaker_1", "speaker_0"))
    with pytest.raises(ValueError, match="split leakage"):
        load_asvspoof_manifests(tmp_path)


def test_both_training_modes_save_reloadable_checkpoints(tmp_path, small_protocols):
    config = load_config()
    config["dataset"]["root"] = str(tmp_path)
    config["training"].update(device="cpu", num_workers=0, batch_size=3, epochs=1)
    for mode, key in (("clean", "model_a"), ("augmented", "model_b")):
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
    results = compute_hypothesis_intervals(
        records, labels,
        {"clean": {"model_a": clean}, "full_telephony": {"model_a": phone, "model_b": clean}},
        threshold=1.0, seed=10, replicates=20, level=0.95, substantial_pp=5.0,
    )
    assert results["valid_replicates"] == 20
    for contrast in results["effects"].values():
        assert contrast["supported"] and contrast["difference_pp"] == 100
        assert contrast["ci_lower_pp"] == contrast["ci_upper_pp"] == 100


def test_aasist_adapter_keeps_spoof_positive_scores():
    class MockUpstream(nn.Module):
        def forward(self, samples):
            assert samples.shape == (2, 64600)
            assert not samples[:, 64000:].count_nonzero()
            genuine_logit = samples[:, 0]
            return None, torch.stack((-genuine_logit, genuine_logit), dim=1)

    samples = torch.zeros(2, 64000)
    samples[:, 0] = torch.tensor([0.2, -0.3])
    scores = AASISTBaseline(MockUpstream(), 64600, torch.device("cpu")).score(samples)
    torch.testing.assert_close(scores, torch.tensor([-0.2, 0.3]))


@pytest.fixture
def calibrated_models(tmp_path, waveform):
    config = load_config()
    config["paths"].update(results_dir=str(tmp_path), reports_dir=str(tmp_path / "reports"))
    audio = tmp_path / "synthetic.wav"
    sf.write(audio, waveform, 16000)
    labels, scores = [0, 0, 1, 1], [-2, -1, 1, 2]
    stats = summarize_scores(labels, scores)
    models = {}
    for key, name, mode in (("model_a", "Model A", "clean"), ("model_b", "Model B", "augmented")):
        checkpoint = tmp_path / f"{key}.pt"
        config["paths"][f"{key}_checkpoint"] = str(checkpoint)
        torch.save({"format_version": 1, "mode": mode, "epoch": 1, "config": config,
                    "model_state_dict": ForensicAudioCNN.from_config(config).state_dict()}, checkpoint)
        models[key] = {
            "model": {"name": name, "checkpoint_version": "test", "checkpoint_sha256": file_sha256(checkpoint)},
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
    assert set(result["models"]) == {"model_a", "model_b"}
    assert json.loads((tmp_path / "calibration.json").read_text()) == result
    assert not (tmp_path / "metrics.json").exists()
    rows, _, reports = AudioComparison(config, "cpu").analyze(audio, simulate=False)
    assert len(rows) == 4 and len(reports) == 4


def test_multi_window_covers_recording_and_preserves_center():
    assert window_starts(3, 4, 2) == (0,)
    assert window_starts(4, 4, 2) == (0,)
    assert window_starts(11, 4, 2) == (0, 2, 3, 4, 6, 7)
    records = tuple(
        AudioRecord(f"trial_{speaker}_{label}", f"speaker_{speaker}", "-", Path("unused"), label, "dev")
        for speaker in range(4) for label in (0, 1)
    )
    calibration, comparison = pilot_records(records, 2, seed=2026)
    assert {record.speaker_id for record in calibration}.isdisjoint(
        record.speaker_id for record in comparison
    )
    assert len(calibration) == len(comparison) == 4


def test_multi_window_short_audio_matches_original_center(tmp_path, small_protocols, calibrated_models):
    config, _, _ = calibrated_models
    records = load_asvspoof_manifests(tmp_path)["dev"]
    model, _ = load_cnn_checkpoint(config["paths"]["model_a_checkpoint"])
    models = {"model_a": model}
    labels, scores, count = score_methods(records, config, models, "full_telephony", torch.device("cpu"))
    assert count == 0
    np.testing.assert_array_equal(labels, [record.label for record in records])
    np.testing.assert_allclose(scores["model_a"]["center"], scores["model_a"]["multi"])
    dataset = AudioDataset.from_config(records, config, condition="full_telephony", include_waveform=False)
    features = torch.stack([sample["features"] for sample in dataset])
    with torch.inference_mode():
        original = model(features).numpy()
    np.testing.assert_allclose(scores["model_a"]["center"], original, rtol=1e-5, atol=1e-6)


def test_independent_window_check_requires_matching_calibration(tmp_path, small_protocols, calibrated_models):
    config, _, _ = calibrated_models
    config["dataset"]["root"] = str(tmp_path)
    config["evaluation"]["bootstrap_replicates"] = 20
    _, identity = load_models_and_metadata(config, torch.device("cpu"))
    calibration = {
        key: {method: {"threshold": 0.0} for method in ("center", "multi")}
        for key in ("model_a", "model_b")
    }
    pilot = tmp_path / "pilot.json"
    pilot.write_text(json.dumps({**identity, "calibration": calibration, "telephone_calibration": calibration}))
    subset = tmp_path / "subset.json"
    subset.write_text(json.dumps({"utterance_ids": ["eval_0", "eval_1", "eval_2"]}))
    results = run_independent_check(config, subset, pilot, "cpu")
    assert (results["trials"], results["genuine"], results["spoof"]) == (3, 1, 2)
    assert results["threshold_improvement"]["model_a"]["difference_pp"] == 0
    assert results["threshold_improvement"]["model_a"]["valid_replicates"] == 20
    pilot.write_text(json.dumps({"calibration": calibration}))
    with pytest.raises(ValueError, match="Pilot calibration does not match"):
        run_independent_check(config, subset, pilot, "cpu")


def test_gradio_comparison_scores_both_models_and_builds_ui(calibrated_models):
    import gradio as gr
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app import AudioComparison, build_app

    config, _, audio = calibrated_models
    comparison = AudioComparison(config, "cpu")
    rows, figure, reports = comparison.analyze(audio, simulate=True)
    assert len(rows) == 4 and all(len(row) == 3 for row in rows)
    assert figure.axes[0].get_ylabel() == "Frequency (kHz)"
    assert len(reports) == 4 and all(Path(report).is_file() for report in reports)
    for path in map(Path, reports):
        if path.suffix == ".json":
            assert json.loads(path.read_text())["condition"] == "full_telephony"
    demo = build_app(comparison)
    audio_config = next(c for c in demo.get_config_file()["components"] if c["type"] == "audio")
    assert audio_config["props"]["sources"] == ["upload", "microphone"]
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
