"""Write calibration.json for the improved Model B from clean and telephone development scores only."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.getcwd())
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from bplus_train import DEV_PARTS, build, dev_eval
from src.forensic_report import file_sha256
from xlsr_heads import balanced_threshold

checkpoint, features = Path("checkpoints/bplus/robust.pt"), Path("data/xlsr_feats")
saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
model = build(saved["name"]).cuda()
model.load_state_dict(saved["state"])
_, _, raw = dev_eval(model, Path("data/bplus"), features)
with np.load(features / "dev.npz") as d:
    labels, split = d["y"], d["split"]
cells = {(c, p): (raw[c][split == p], labels[split == p]) for c in raw for p in DEV_PARTS}
t = balanced_threshold(cells)
s = np.concatenate([v for v, _ in cells.values()])
y = np.concatenate([l for _, l in cells.values()])
w = np.concatenate([np.where(l == 1, 1 / (l == 1).sum(), 1 / (l == 0).sum()) for _, l in cells.values()])
w *= len(w) / w.sum()
fit = LogisticRegression(max_iter=1000).fit(s[:, None], y, sample_weight=w)  # weights make the prior 0.5
far = float(np.average(s[y == 0] >= t, weights=w[y == 0]))
miss = float(np.average(s[y == 1] < t, weights=w[y == 1]))
calibration = {
    "model": {"name": "Model B, improved", "checkpoint_version": f"{saved['name']}-epoch-{saved['epoch']}",
              "checkpoint_sha256": file_sha256(checkpoint)},
    "threshold": t,
    "calibration_scope": "Clean and simulated telephone development",
    "dev_metrics": {"eer_percent": 50 * (far + miss), "far_at_clean": far, "miss_at_clean": miss},
    "lr_calibration": {"slope": float(fit.coef_[0, 0]), "dev_spoof_prior": 0.5, "log_lr_intercept": float(fit.intercept_[0])},
}
checkpoint.with_name("calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
print(json.dumps(calibration, indent=2))
