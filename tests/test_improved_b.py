"""Checks for the improved Model B and the evidence panel in the local app."""
import json
from pathlib import Path

import pytest
import torch

from src.forensic_report import file_sha256
from src.interface import evidence_panel
from src.robust_cnn import RobustCNN, RobustDetector
from tests.test_pipeline import calibrated_models, waveform  # noqa: F401


@pytest.fixture
def improved(tmp_path, calibrated_models):  # noqa: F811
    config, models, audio = calibrated_models
    checkpoint, calibration = tmp_path / "robust.pt", tmp_path / "robust.json"
    torch.save({"name": "robust", "epoch": 1, "state": RobustCNN().state_dict()}, checkpoint)
    settings = {**models["model_b"], "threshold": 0.25, "calibration_scope": "Clean and telephone development",
                "model": {"name": "Model B, improved", "checkpoint_version": "test", "checkpoint_sha256": file_sha256(checkpoint)}}
    calibration.write_text(json.dumps(settings), encoding="utf-8")
    config["paths"].update(model_b_plus_checkpoint=str(checkpoint), model_b_plus_calibration=str(calibration))
    return config, audio


def test_app_scores_improved_model_with_its_own_threshold(improved):
    from app import AudioComparison

    config, audio = improved
    comparison = AudioComparison(config, "cpu")
    rows, _, reports = comparison.analyze(audio, simulate=False)
    column = list(comparison.names).index("model_b_plus") + 1
    assert rows[1][column] == "0.25" and all(len(row) == 5 for row in rows) and len(reports) == 8
    assert sum(Path(report).name.startswith("model_b_improved_") for report in reports) == 2


def test_app_opens_without_the_improved_checkpoint(improved):
    from app import AudioComparison

    config, _ = improved
    Path(config["paths"]["model_b_plus_checkpoint"]).unlink()
    assert list(AudioComparison(config, "cpu").names) == ["model_a", "model_b", "model_c"]


def test_detector_rejects_a_checkpoint_that_does_not_match_its_calibration(improved):
    config, _ = improved
    checkpoint = Path(config["paths"]["model_b_plus_checkpoint"])
    torch.save({"name": "robust", "epoch": 2, "state": RobustCNN().state_dict()}, checkpoint)
    with pytest.raises(ValueError, match="does not match"):
        RobustDetector(checkpoint, config["paths"]["model_b_plus_calibration"], torch.device("cpu"))


def test_evidence_panel_counts_flags_by_each_threshold():
    names = {"a": "Model A", "b": "Model B"}
    lr = {"slope": 1.0, "log_lr_intercept": 0.0}
    calibration = {"a": {"threshold": 0.0, "lr_calibration": lr}, "b": {"threshold": 3.0, "lr_calibration": lr}}
    panel = evidence_panel(names, calibration, [1.0, 1.0], simulated=True)
    assert "1 of 2 detectors flag this recording as spoofed" in panel and "simulated telephone channel" in panel
    assert panel.count("Spoof flagged") == 1 and panel.count("No spoof flag") == 1
    assert "Not analyzed" in evidence_panel(names, calibration)
