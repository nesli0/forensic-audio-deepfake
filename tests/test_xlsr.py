"""Checks for the XLS-R head, without the real backbone."""
import json

import pytest
import torch

from src.forensic_report import file_sha256
from src.xlsr import LAYERS, Head, XLSRDetector, load_heads


def save_head(folder):
    head = Head(torch.zeros(1, 4), torch.ones(1, 4), [2])
    head.weight.data[:] = 1.0
    head.bias.data[:] = 0.5
    torch.save({"name": "test", "heads": [{"layers": [2], "hidden": 0, "state": head.state_dict()}]}, folder / "head.pt")


def test_saved_head_restores_the_same_score(tmp_path):
    save_head(tmp_path)
    _, heads = load_heads(tmp_path / "head.pt")
    x = torch.zeros(1, len(LAYERS), 4)
    x[:, 2] = 2.0
    assert heads[0](x).item() == pytest.approx(8.5)


def test_detector_rejects_a_head_that_does_not_match_its_calibration(tmp_path):
    pytest.importorskip("transformers")
    save_head(tmp_path)
    (tmp_path / "calibration.json").write_text(json.dumps({"model": {"checkpoint_sha256": "0" * 64}}), encoding="utf-8")
    assert file_sha256(tmp_path / "head.pt") != "0" * 64
    with pytest.raises(ValueError, match="does not match"):
        XLSRDetector(tmp_path, torch.device("cpu"))
